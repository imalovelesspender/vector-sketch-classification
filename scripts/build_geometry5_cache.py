#!/usr/bin/env python
"""Derive the Geometry5 train/valid cache from the verified Point3 (stroke-3) cache.

    python scripts/build_geometry5_cache.py \
        --point3-cache results/retrieval/cache/experiment_345_seed42 \
        --out <dir>/experiment_345_seed42_geometry5 [--check-anson-hashes]

The Point3 cache (built on Kaggle) and Anson's geometry5_full_cache_20261118 select the
same sketches in the same order: ids.npy, labels.npy and offsets.npy rebuilt from the
Point3 cache have exactly the SHA-256 values recorded in Anson's training protocol
(docs: GEOMETRY5 section of RETRIEVAL_BACKEND.md). The two extra columns are computed
with Anson's own ``geometry5()`` (experiments/geometry_ablation/data.py, unchanged):

    centered_xy = cumsum(dx, dy) * coordinate_scale, minus its per-sketch mean

The output uses Anson's memmap layout (points [N,5], offsets, labels, ids.npy, manifest.json),
so ``src.retrieval.data.open_split`` reads it the same way as his cache. ``--check-anson-hashes``
compares every written .npy with his protocol's SHA-256 values (points included).
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.geometry_ablation.data import geometry5  # noqa: E402  (Anson's exact feature code)
from src.retrieval.data import read_ids  # noqa: E402

# Anson's checkpoint / manifest scale (Point3 cache metadata: 0.12035210854952101; same float32 value).
GEOMETRY5_SCALE = 0.12035210854952105
ANSON_CACHE_SHA256 = {  # docs/experiments/geometry5_reduced_20261127/protocol.json (origin/anson/sketch-web-demo)
    "train": {"ids.npy": "8c718e519fbc67a36bc21ae0b93cb165cd282517f85707f023f63858aea7193e",
              "labels.npy": "a9785a9cb7621d8965ec3666811899d581ba6d115c6a85c3a828b55a322505ad",
              "offsets.npy": "236cd0a16b22fc8b2f16d5789dcc0f8effddf83c249b7231049a3cc5f70d8d12",
              "points.npy": "ed338480b5bcf535eb7b70d21edd62b2d22d3a545327ef7af1fcf80165652858"},
    "valid": {"ids.npy": "804b62c3382347e36d11e6ab70c186cb3bb0462d4aefd8423f8da188d512c283",
              "labels.npy": "fab377085a73e842c956c9129ff20d58eb64398f75298d4eb27d4d5f5803977b",
              "offsets.npy": "8ce2115529fe66fd7f1cbdcc39806723847814b0ea66fa36f41e1c606155d681",
              "points.npy": "a11d419aebf04cd828c65418e20f238917aef9759472da5973f7485f21279c62"},
}
COLUMNS = ["dx", "dy", "pen_up", "centered_x", "centered_y"]


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_split(src: Path, dst: Path, split: str):
    s, d = src / split, dst / split
    d.mkdir(parents=True, exist_ok=False)
    p3 = np.load(s / "points.npy", mmap_mode="r")
    offsets = np.load(s / "offsets.npy")
    labels = np.load(s / "labels.npy")
    ids = np.array(read_ids(s), dtype="<U100")
    pts = np.lib.format.open_memmap(d / "points.npy", mode="w+", dtype=np.float32, shape=(len(p3), 5))
    for i in range(len(labels)):
        a, b = offsets[i], offsets[i + 1]
        pts[a:b] = geometry5(np.asarray(p3[a:b]), GEOMETRY5_SCALE)
        if (i + 1) % 200_000 == 0:
            print(f"  {split}: {i + 1:,}/{len(labels):,}", flush=True)
    pts.flush(); del pts
    for name, arr in [("offsets.npy", offsets.astype(np.int64)), ("labels.npy", labels.astype(np.int64)),
                      ("ids.npy", ids)]:
        m = np.lib.format.open_memmap(d / name, mode="w+", dtype=arr.dtype, shape=arr.shape)
        m[:] = arr; m.flush(); del m
    return {n: sha(d / n) for n in ["points.npy", "offsets.npy", "labels.npy", "ids.npy"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--point3-cache", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--splits", nargs="+", default=["train", "valid"])
    ap.add_argument("--check-anson-hashes", action="store_true")
    a = ap.parse_args()
    src, dst = Path(a.point3_cache), Path(a.out)
    dst.mkdir(parents=True, exist_ok=True)
    meta = json.loads((src / "train" / "metadata.json").read_text())
    hashes, mismatches = {}, []
    for split in a.splits:
        hashes[split] = build_split(src, dst, split)
        for name, h in hashes[split].items():
            ok = ANSON_CACHE_SHA256.get(split, {}).get(name) == h
            print(f"{split}/{name}: {h[:16]}  {'matches Anson' if ok else 'DIFFERS from Anson'}")
            if not ok:
                mismatches.append(f"{split}/{name}")
    manifest = dict(categories=meta["categories"], coordinate_scale=GEOMETRY5_SCALE, seed=42,
                    train_per_class=5000, valid_per_class=500, input_columns=COLUMNS, test_used=False,
                    cache_format="npy_memmap", derived_from=str(src.resolve()),
                    feature_code="experiments/geometry_ablation/data.py:geometry5 (Anson, unchanged)",
                    sha256=hashes, matches_anson_protocol_sha256=not mismatches, mismatches=mismatches)
    (dst / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    if a.check_anson_hashes and mismatches:
        raise SystemExit(f"hash mismatch with Anson's training cache: {mismatches}")


if __name__ == "__main__":
    main()
