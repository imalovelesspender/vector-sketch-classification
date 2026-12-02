#!/usr/bin/env python
"""Evaluate retrieval (Precision@K), classification (classifier / kNN / fused) and latency.

    python scripts/evaluate_retrieval.py --checkpoint <run>/best.pt \
        --database results/retrieval/db_L6_H4_D128 \
        --cache-root <dir>/data/experiment_345_seed42 --out results/retrieval/eval_L6_H4_D128

Queries come from the VALIDATION split; the database holds only TRAIN sketches,
so a query can never retrieve itself (splits are disjoint by sample ID; checked).
kNN/fusion hyper-parameters are chosen on half A of validation (fixed per-class
random half, seed 0) and reported on the other half B. The checkpoint itself was
selected on validation accuracy (best epoch = last epoch, 10/10), so validation
numbers are not a held-out test estimate. The test split is not used: the
verified 345-class cache contains only train and valid, and test evaluation must
stay a separate, explicit step (--split test requires --allow-test).
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.retrieval.data import open_split  # noqa: E402
from src.retrieval.database import (EmbeddingDatabase, PredictionSettings, RetrievalService,  # noqa: E402
                                    embed_split, knn_vote)
from src.retrieval.models import load_model  # noqa: E402
from src.retrieval.preprocess import stroke3_to_polylines  # noqa: E402

KS = (1, 5, 10, 20, 50, 100)
KNN_KS = (1, 5, 10, 20, 50, 100)
TEMPS = (None, 0.01, 0.02, 0.05, 0.1)
ALPHAS = tuple(round(a, 2) for a in np.linspace(0, 1, 11))


def search_all(db: EmbeddingDatabase, q: np.ndarray, k: int, chunk: int):
    idx = np.empty((len(q), k), dtype=np.int64)
    sims = np.empty((len(q), k), dtype=np.float32)
    t0 = time.perf_counter()
    for s in range(0, len(q), chunk):
        i, v = db.search(torch.from_numpy(q[s:s + chunk]), k)
        idx[s:s + chunk], sims[s:s + chunk] = i, v
        if (s // chunk) % 100 == 0:
            print(f"  searched {s + len(i):,}/{len(q):,} ({time.perf_counter() - t0:.0f}s)", flush=True)
    return idx, sims


def acc(dist, y):
    return float((dist.argmax(1) == y).mean())


def top5(dist, y):
    return float((np.argsort(-dist, axis=1)[:, :5] == y[:, None]).any(1).mean())


def softmax(z):
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def pct(x):
    return round(100 * x, 2)


def latency(service: RetrievalService, split, indices, warmup=20):
    rows = {"preprocess_ms": [], "embed_ms": [], "predict_ms": [], "retrieve_top5_ms": [], "total_ms": []}
    for n, j in enumerate(indices):
        a, b = split.offsets[j], split.offsets[j + 1]
        lines = stroke3_to_polylines(np.asarray(split.points[a:b, :3]))
        payload = {"format": "points", "strokes": [[[x * 400, y * 400] for x, y in l] for l in lines]}
        t0 = time.perf_counter()
        from src.retrieval.preprocess import prepare_input
        s3, _ = prepare_input(payload, service.model.max_length)
        t1 = time.perf_counter()
        emb = service.model.embed(torch.from_numpy(s3)[None], torch.tensor([len(s3)]))
        if emb.device.type == "mps":
            torch.mps.synchronize()
        t2 = time.perf_counter()
        service.predict(emb)
        t3 = time.perf_counter()
        service.retrieve(emb, 5, include_strokes=True)
        t4 = time.perf_counter()
        if n >= warmup:
            for key, v in zip(rows, (t1 - t0, t2 - t1, t3 - t2, t4 - t3, t4 - t0)):
                rows[key].append(1000 * v)
    return {k: dict(mean=round(float(np.mean(v)), 2), p50=round(float(np.percentile(v, 50)), 2),
                    p95=round(float(np.percentile(v, 95)), 2), n=len(v)) for k, v in rows.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--database", required=True)
    ap.add_argument("--cache-root", required=True)
    ap.add_argument("--split", default="valid", choices=["valid", "test"])
    ap.add_argument("--allow-test", action="store_true")
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--search-device", default="auto")
    ap.add_argument("--chunk", type=int, default=128)
    ap.add_argument("--latency-queries", type=int, default=520)
    ap.add_argument("--embed-batch", type=int, default=512, help="batch size for bulk query embedding")
    ap.add_argument("--embed-device", default=None, help="device for bulk query embedding (default: --device)")
    ap.add_argument("--settings", default=None,
                    help="test only: prediction_settings.json chosen on validation (no tuning on test)")
    ap.add_argument("--canvas-check", type=int, default=20, help="valid sketches per class for the canvas-path check")
    args = ap.parse_args()
    if args.split == "test" and not args.allow_test:
        raise SystemExit("Refusing to evaluate on test without --allow-test (keep the test split for the final run).")
    if args.split == "test" and not args.settings:
        raise SystemExit("Test evaluation needs --settings from the validation run; nothing is tuned on test.")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    model = load_model(args.checkpoint, device=args.device)
    sdev = args.search_device
    if sdev == "auto":
        sdev = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    db = EmbeddingDatabase(args.database, device=sdev)
    assert db.meta["model"]["checkpoint_sha256"] == model.checkpoint_sha256, "db/checkpoint mismatch"
    split, ids, meta = open_split(args.cache_root, args.split, verify=True)
    overlap = set(ids) & set(db.ids)
    assert not overlap, f"{len(overlap)} query IDs are in the database"
    y = np.asarray(split.labels).astype(np.int64)
    C = len(db.categories)
    assert meta["categories"] == db.categories

    emb_path = out / f"{args.split}_embeddings.npy"
    if emb_path.is_file():
        emb = np.load(emb_path)
    else:
        t0 = time.perf_counter()
        emb_model = load_model(args.checkpoint, device=args.embed_device) if args.embed_device else model
        emb = embed_split(emb_model, split, np.arange(len(split)), args.embed_batch, log_every=100)
        print(f"embedded {len(emb):,} queries in {time.perf_counter() - t0:.0f}s", flush=True)
        np.save(emb_path, emb)
    logits = model.classify_from_embedding(torch.from_numpy(emb)).cpu().numpy()
    probs = softmax(logits.astype(np.float64))

    nn_path = out / f"{args.split}_neighbors_top{max(KS)}.npz"
    if nn_path.is_file():
        z = np.load(nn_path); nidx, nsim = z["idx"], z["sims"]
    else:
        t0 = time.perf_counter()
        nidx, nsim = search_all(db, emb, max(KS), args.chunk)
        print(f"search done in {time.perf_counter() - t0:.0f}s", flush=True)
        np.savez(nn_path, idx=nidx, sims=nsim)
    nlab = db.labels[nidx]
    same = nlab == y[:, None]

    rng = np.random.default_rng(0)
    half_a = np.zeros(len(y), dtype=bool)
    for c in range(C):
        members = np.flatnonzero(y == c)
        half_a[rng.permutation(members)[:len(members) // 2]] = True
    half_b = ~half_a

    def retrieval_metrics(mask):
        r = {f"P@{k}": pct(same[mask, :k].mean()) for k in KS}
        r.update({f"hit@{k}": pct(same[mask, :k].any(1).mean()) for k in (1, 5, 10)})
        # mean average precision over the top-100 list (precision at each relevant rank)
        s = same[mask, :100].astype(np.float64)
        prec = np.cumsum(s, 1) / np.arange(1, 101)
        denom = np.maximum(s.sum(1), 1)
        r["mAP@100"] = pct(((prec * s).sum(1) / denom).mean())
        return r

    probs = probs.astype(np.float32)
    if args.split == "test":
        st = json.loads(Path(args.settings).read_text())
        if st.get("checkpoint_sha256") != model.checkpoint_sha256:
            raise SystemExit("settings were chosen for a different checkpoint")
        kd = knn_vote(nlab, nsim, C, st["knn_k_vote_only"], st["knn_temperature_vote_only"]) \
            if "knn_k_vote_only" in st else knn_vote(nlab, nsim, C, st["knn_k"], st["knn_temperature"])
        fd = (1 - st["fusion_alpha"]) * probs + st["fusion_alpha"] * knn_vote(nlab, nsim, C, st["knn_k"], st["knn_temperature"])
        allm = np.ones(len(y), bool)
        results = dict(
            split="test", queries=int(len(y)), database_size=len(db), database_split=db.meta["split"],
            model=model.describe(), settings_from=str(args.settings), settings=st,
            protocol="held-out test; all settings fixed on validation beforehand; nothing tuned on test",
            test=dict(n=int(len(y)),
                      classifier=dict(top1=pct(acc(probs, y)), top5=pct(top5(probs, y))),
                      knn=dict(top1=pct(acc(kd, y)), top5=pct(top5(kd, y)),
                               k=st.get("knn_k_vote_only", st["knn_k"]),
                               temperature=st.get("knn_temperature_vote_only", st["knn_temperature"])),
                      fused=dict(top1=pct(acc(fd, y)), top5=pct(top5(fd, y)), k=st["knn_k"],
                                 temperature=st["knn_temperature"], alpha=st["fusion_alpha"]),
                      retrieval=retrieval_metrics(allm)))
        (out / "metrics_test.json").write_text(json.dumps(results, indent=2) + "\n")
        print(json.dumps(results["test"], indent=2))
        return

    # ---- hyper-parameter grid, chosen on half A ----
    grid = []
    for k in KNN_KS:
        for t in TEMPS:
            d = knn_vote(nlab, nsim, C, k, t).astype(np.float32)
            for a in ALPHAS:
                f = (1 - a) * probs + a * d
                grid.append(dict(k=k, temperature=t, alpha=a, acc_A=acc(f[half_a], y[half_a]),
                                 acc_B=acc(f[half_b], y[half_b])))
    knn_only = [g for g in grid if g["alpha"] == 1.0]
    best_knn = max(knn_only, key=lambda g: g["acc_A"])
    best_fused = max(grid, key=lambda g: g["acc_A"])

    kd_all = knn_vote(nlab, nsim, C, best_knn["k"], best_knn["temperature"])
    fd_all = (1 - best_fused["alpha"]) * probs + best_fused["alpha"] * knn_vote(
        nlab, nsim, C, best_fused["k"], best_fused["temperature"])
    default_knn = knn_vote(nlab, nsim, C, 10, 0.05)

    def report(mask):
        kd, fd = kd_all, fd_all
        return dict(
            n=int(mask.sum()),
            classifier=dict(top1=pct(acc(probs[mask], y[mask])), top5=pct(top5(probs[mask], y[mask]))),
            knn=dict(top1=pct(acc(kd[mask], y[mask])), top5=pct(top5(kd[mask], y[mask])),
                     k=best_knn["k"], temperature=best_knn["temperature"]),
            fused=dict(top1=pct(acc(fd[mask], y[mask])), top5=pct(top5(fd[mask], y[mask])),
                       k=best_fused["k"], temperature=best_fused["temperature"], alpha=best_fused["alpha"]),
            retrieval=retrieval_metrics(mask),
        )

    results = dict(
        split=args.split, queries=int(len(y)), database_size=len(db), database_split=db.meta["split"],
        model=model.describe(),
        protocol=("kNN/fusion settings chosen on validation half A (per-class random half, seed 0); "
                  "half B is the reported number. Checkpoint epoch was selected on full validation accuracy."),
        half_B_reported=report(half_b), half_A_tuning=report(half_a), full_split=report(np.ones(len(y), bool)),
        selected=dict(knn=best_knn, fused=best_fused),
        default_knn_k10_t005=dict(acc_B=pct(acc(default_knn[half_b], y[half_b]))),
    )
    (out / "grid.json").write_text(json.dumps(grid, indent=1) + "\n")
    settings = dict(knn_k=best_fused["k"], knn_temperature=best_fused["temperature"],
                    fusion_alpha=best_fused["alpha"],
                    default_method="fused" if best_fused["acc_A"] > max(g["acc_A"] for g in grid if g["alpha"] == 0) else "classifier",
                    knn_k_vote_only=best_knn["k"], knn_temperature_vote_only=best_knn["temperature"],
                    chosen_on=f"{args.split} half A", checkpoint_sha256=model.checkpoint_sha256)
    (out / "prediction_settings.json").write_text(json.dumps(settings, indent=2) + "\n")

    # ---- canvas-path check: re-draw stored sketches as pixel polylines and send through
    # the live-drawing preprocessing (resize to 340 px + RDP 2.0), versus the cached input.
    sub = np.concatenate([np.flatnonzero(y == c)[np.flatnonzero(half_b[y == c])[:args.canvas_check]] for c in range(C)])
    service = RetrievalService.__new__(RetrievalService)
    service.model, service.db = model, db
    service.split, _, _ = open_split(args.cache_root, db.meta["split"], verify=False)  # neighbours' strokes
    service.settings = PredictionSettings(**{k: settings[k] for k in ("knn_k", "knn_temperature", "fusion_alpha", "default_method")})
    from src.retrieval.preprocess import prepare_input
    canvas_pred, lens_in, lens_out = [], [], []
    for j in sub:
        a, b = split.offsets[j], split.offsets[j + 1]
        lines = stroke3_to_polylines(np.asarray(split.points[a:b, :3]))
        s3, info = prepare_input({"format": "points", "strokes": [[[x * 400, yy * 400] for x, yy in l] for l in lines]})
        e = model.embed(torch.from_numpy(s3)[None], torch.tensor([len(s3)]))
        canvas_pred.append(int(model.classify_from_embedding(e).argmax(1)))
        lens_in.append(int(b - a)); lens_out.append(len(s3))
    canvas_pred = np.array(canvas_pred)
    results["canvas_path_check"] = dict(
        n=int(len(sub)), note="half-B validation sketches rendered to 400-px polylines and re-preprocessed",
        classifier_top1_cached_input=pct(float((logits[sub].argmax(1) == y[sub]).mean())),
        classifier_top1_canvas_path=pct(float((canvas_pred == y[sub]).mean())),
        agreement_with_cached=pct(float((canvas_pred == logits[sub].argmax(1)).mean())),
        median_len_cached=float(np.median(lens_in)), median_len_canvas=float(np.median(lens_out)))

    # ---- latency: single query, full path (canvas points -> preprocess -> embed -> kNN predict -> top-5)
    lat_idx = np.random.default_rng(1).choice(np.flatnonzero(half_b), args.latency_queries, replace=False)
    results["latency_single_query"] = dict(model_device=str(model.device), search_device=sdev,
                                           torch_threads=torch.get_num_threads(), **latency(service, split, lat_idx))
    if sdev != "cpu":
        service.db = EmbeddingDatabase(args.database, device="cpu")
        results["latency_single_query_cpu_search"] = latency(service, split, lat_idx[:220])
    (out / "metrics.json").write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps({k: results[k] for k in ("half_B_reported", "selected", "canvas_path_check",
                                               "latency_single_query")}, indent=2))


if __name__ == "__main__":
    main()
