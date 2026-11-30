#!/usr/bin/env python
"""End-to-end check of a RUNNING backend that serves the real checkpoint + database.

    RETRIEVAL_CONFIG=configs/retrieval_backend.json uvicorn src.api.app:create_app --factory --port 8000 &
    python scripts/verify_real_backend.py --url http://127.0.0.1:8000 \
        --cache-root results/retrieval/cache/experiment_345_seed42 \
        --checkpoint results/retrieval/checkpoints/L6_H4_D128/best.pt \
        [--frontend-preprocess path/to/frontend/preprocess.py] --out verification.json

Everything goes through HTTP, exactly as a frontend would call it:
  1. /health and /info: the server runs the expected checkpoint (SHA-256) and a 1.725M-sketch train database;
  2. sketch-to-sketch, exactness: train sketches sent back as stroke-3 must retrieve themselves at rank 1
     (cosine ~1), and must disappear when passed in exclude_ids;
  3. sketch-to-sketch and sketch-to-label on VALIDATION sketches (never in the database) drawn as canvas
     polylines: Precision@5 of /query results, label accuracy of classifier / kNN / fused;
  4. Anson's frontend path: his preprocess() (box 255, rounding) + POST /classify with his request schema;
  5. per-endpoint latency (client-measured round trip).
The validation sample is a fixed random draw (seed 3); the test split is never read.
"""
import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

import httpx
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.retrieval.data import COORDINATE_SCALE, open_split  # noqa: E402
from src.retrieval.models import file_sha256  # noqa: E402
from src.retrieval.preprocess import stroke3_to_polylines  # noqa: E402


def stats(v):
    return dict(p50=round(float(np.percentile(v, 50)), 2), p95=round(float(np.percentile(v, 95)), 2),
                mean=round(float(np.mean(v)), 2), n=len(v))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--cache-root", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--frontend-preprocess", default=None, help="Anson's frontend/preprocess.py (optional)")
    ap.add_argument("--n-valid", type=int, default=1035, help="validation queries (3 per class by default)")
    ap.add_argument("--n-self", type=int, default=100)
    ap.add_argument("--canvas-px", type=float, default=600.0, help="size the sketches are 'drawn' at")
    ap.add_argument("--database", default=None,
                    help="database dir; needed when it indexes a per-class subset (self-retrieval then samples from it)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    client = httpx.Client(base_url=args.url, timeout=60)
    report, failures = {}, []

    def check(cond, msg):
        if not cond:
            failures.append(msg)
        return cond

    # 1. what is being served
    health = client.get("/health").json()
    info = client.get("/info").json()
    sha = file_sha256(args.checkpoint)
    check(info["model"]["checkpoint_sha256"] == sha, "server checkpoint SHA differs from --checkpoint")
    check(info["database"]["model"]["checkpoint_sha256"] == sha, "database built from another checkpoint")
    report["served"] = dict(health=health, checkpoint_sha256=sha, architecture=info["model"]["architecture"],
                            config=info["model"]["config"],
                            database_size=info["database"]["size"], database_split=info["database"]["split"],
                            settings=info["settings"])
    categories = client.get("/categories").json()["categories"]

    train, train_ids, _ = open_split(args.cache_root, "train", verify=False)
    valid, valid_ids, vmeta = open_split(args.cache_root, "valid", verify=True)
    assert vmeta["categories"] == categories

    def s3(split, j):
        a, b = split.offsets[j], split.offsets[j + 1]
        return np.asarray(split.points[a:b, :3])

    # 2. exact self-retrieval of database sketches
    rng = np.random.default_rng(3)
    self_ok, self_sims, excl_ok, lat_self = 0, [], 0, []
    pool = np.load(Path(args.database) / "cache_indices.npy") if args.database else np.arange(len(train))
    check(len(pool) == info["database"]["size"], "database size differs from --database / train split")
    for j in rng.choice(pool, args.n_self, replace=False):
        body = {"format": "stroke3", "strokes": s3(train, j).tolist(), "k": 5, "include_strokes": False}
        t0 = time.perf_counter(); r = client.post("/retrieve", json=body).json(); lat_self.append(1000 * (time.perf_counter() - t0))
        self_ok += r["results"][0]["id"] == train_ids[j]
        self_sims.append(r["results"][0]["similarity"])
        r2 = client.post("/retrieve", json={**body, "exclude_ids": [train_ids[j]]}).json()
        excl_ok += train_ids[j] not in [x["id"] for x in r2["results"]] and len(r2["results"]) == 5
    check(self_ok == args.n_self, f"self-retrieval rank-1 {self_ok}/{args.n_self}")
    check(excl_ok == args.n_self, f"exclusion {excl_ok}/{args.n_self}")
    report["self_retrieval_train"] = dict(n=args.n_self, rank1_is_itself=self_ok, min_similarity=round(min(self_sims), 6),
                                          exclude_ids_removes_it=excl_ok)

    # 3. validation sketches as canvas drawings -> /query, /predict
    per_class = max(1, args.n_valid // len(categories))
    labels = np.asarray(valid.labels)
    pick = np.concatenate([rng.choice(np.flatnonzero(labels == c), per_class, replace=False) for c in range(len(categories))])
    p5, hits = [], {"classifier": 0, "knn": 0, "fused": 0, "served_label": 0}
    lat_q, lat_p, examples = [], [], []
    anson = {"correct": 0, "agree_with_points_path": 0, "p5": [], "lat": [], "lengths": []} if args.frontend_preprocess else None
    if anson is not None:
        spec = importlib.util.spec_from_file_location("anson_frontend_preprocess", args.frontend_preprocess)
        fp = importlib.util.module_from_spec(spec); spec.loader.exec_module(fp)
    for n, j in enumerate(pick):
        truth = categories[int(labels[j])]
        lines = stroke3_to_polylines(s3(valid, j))
        canvas = [[[x * args.canvas_px, y * args.canvas_px] for x, y in l] for l in lines]
        t0 = time.perf_counter()
        q = client.post("/query", json={"format": "points", "strokes": canvas, "k": 5, "include_strokes": True}).json()
        lat_q.append(1000 * (time.perf_counter() - t0))
        t0 = time.perf_counter()
        pr = client.post("/predict", json={"format": "points", "strokes": canvas, "top_n": 5}).json()
        lat_p.append(1000 * (time.perf_counter() - t0))
        check(pr["prediction"] == q["prediction"], f"/predict and /query disagree on {valid_ids[j]}")
        check(all(r["strokes"] for r in q["results"]), "missing neighbour strokes")
        p5.append(np.mean([r["label"] == truth for r in q["results"]]))
        for m in ("classifier", "knn", "fused"):
            hits[m] += q["prediction"][m][0]["label"] == truth
        hits["served_label"] += q["prediction"]["label"] == truth
        if n < 5:
            examples.append(dict(query_id=valid_ids[j], truth=truth, predicted=q["prediction"]["label"],
                                 top5=[(r["id"], r["label"], r["similarity"]) for r in q["results"]]))
        if anson is not None:
            pts = fp.preprocess([np.asarray(l) for l in canvas], COORDINATE_SCALE, 255.0, 2.0)
            req = {"format": "stroke3", "points": [[float(a), float(b), int(c)] for a, b, c in pts],
                   "length": len(pts), "top_k": 5}
            t0 = time.perf_counter(); c = client.post("/classify", json=req); anson["lat"].append(1000 * (time.perf_counter() - t0))
            check(c.status_code == 200, f"/classify {c.status_code} {c.text[:200]}")
            c = c.json()
            anson["correct"] += c["predictions"][0]["label"] == truth
            anson["agree_with_points_path"] += c["predictions"][0]["label"] == q["prediction"]["label"]
            anson["p5"].append(np.mean([x["label"] == truth for x in c["neighbors"]]))
            anson["lengths"].append(len(pts))
    N = len(pick)
    report["validation_queries"] = dict(
        n=N, per_class=per_class, drawn_at_px=args.canvas_px, endpoint="/query (format=points)",
        precision_at_5=round(100 * float(np.mean(p5)), 2),
        top1_accuracy={m: round(100 * v / N, 2) for m, v in hits.items()}, examples=examples)
    if anson is not None:
        report["anson_frontend_path"] = dict(
            n=N, preprocess="origin/retrieval-frontend frontend/preprocess.py (box 255, RDP 2, rounding)",
            endpoint="/classify", top1_accuracy=round(100 * anson["correct"] / N, 2),
            precision_at_5=round(100 * float(np.mean(anson["p5"])), 2),
            same_label_as_points_path=round(100 * anson["agree_with_points_path"] / N, 2),
            median_length=float(np.median(anson["lengths"])), latency_ms=stats(anson["lat"]))
    report["latency_round_trip_ms"] = {"/query k=5 with strokes": stats(lat_q[10:]), "/predict": stats(lat_p[10:]),
                                       "/retrieve stroke3 k=5": stats(lat_self[10:])}
    report["failures"] = failures
    report["passed"] = not failures
    print(json.dumps(report, indent=2))
    if args.out:
        Path(args.out).write_text(json.dumps(report, indent=2) + "\n")
    sys.exit(0 if not failures else 1)


if __name__ == "__main__":
    main()
