#!/usr/bin/env python
"""End-to-end HTTP latency of a running backend (client-measured, sequential requests).

    python scripts/benchmark_api.py --url http://127.0.0.1:8000 \
        --cache-root results/retrieval/cache/experiment_345_seed42 --n 300

Query drawings are validation sketches rendered to 400-px canvas polylines, posted
to /query (prediction + top-5 with strokes), like the drawing frontend would.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import httpx
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.retrieval.data import open_split  # noqa: E402
from src.retrieval.preprocess import stroke3_to_polylines  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--cache-root", required=True)
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    split, ids, meta = open_split(args.cache_root, "valid", verify=False)
    pick = np.random.default_rng(2).choice(len(split), args.n + args.warmup, replace=False)
    client = httpx.Client(base_url=args.url, timeout=30)
    client.get("/health").raise_for_status()
    client_ms, server_ms, correct = [], [], 0
    for n, j in enumerate(pick):
        a, b = split.offsets[j], split.offsets[j + 1]
        lines = stroke3_to_polylines(np.asarray(split.points[a:b, :3]))
        body = {"format": "points", "strokes": [[[x * 400, y * 400] for x, y in l] for l in lines], "k": 5}
        t0 = time.perf_counter()
        r = client.post("/query", json=body)
        dt = 1000 * (time.perf_counter() - t0)
        r.raise_for_status()
        if n >= args.warmup:
            js = r.json()
            client_ms.append(dt); server_ms.append(js["latency_ms"])
            correct += js["prediction"]["label"] == meta["categories"][int(split.labels[j])]
    stat = lambda v: dict(mean=round(float(np.mean(v)), 2), p50=round(float(np.percentile(v, 50)), 2),
                          p95=round(float(np.percentile(v, 95)), 2))
    res = dict(endpoint="/query (k=5, strokes included)", n=len(client_ms), client_round_trip_ms=stat(client_ms),
               server_processing_ms=stat(server_ms), label_correct_in_sample=round(100 * correct / len(client_ms), 2),
               note="sequential requests from the same machine; validation sketches")
    print(json.dumps(res, indent=2))
    if args.out:
        Path(args.out).write_text(json.dumps(res, indent=2) + "\n")


if __name__ == "__main__":
    main()
