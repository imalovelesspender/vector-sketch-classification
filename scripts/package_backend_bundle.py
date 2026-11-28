#!/usr/bin/env python
"""Package (or verify) everything a teammate needs to run the backend without Kaggle access.

    # on the machine that has the files
    python scripts/package_backend_bundle.py pack --config configs/retrieval_backend.json \
        --out ~/vsc_backend_bundle_L6_H4_D128 [--no-database]

    # after copying/downloading the folder, from the repo root
    python scripts/package_backend_bundle.py verify --bundle results/retrieval/bundle_L6_H4_D128

Bundle layout (paths match configs/retrieval_backend.bundle.json):
    checkpoint/best.pt                         12.7 MB  stroke-3 Transformer 6L/4H/d128
    cache/experiment_345_seed42/train/*        1.1 GB   train sketches (strokes shown as neighbours)
    database/*                                 0.9 GB   1.725M train embeddings (skip with --no-database
                                                        and rebuild: scripts/build_embedding_db.py, ~10 min)
    MANIFEST.json                                       SHA-256 of every file + provenance
Only the TRAIN split is packaged (validation is only needed for evaluation; test is never included).
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.retrieval.models import file_sha256  # noqa: E402

CACHE_FILES = ["points.npy", "offsets.npy", "labels.npy", "sample_ids.txt.gz", "metadata.json"]
DB_FILES = ["embeddings.npy", "labels.npy", "ids.txt.gz", "cache_indices.npy", "meta.json"]


def pack(args):
    cfg = json.loads(Path(args.config).read_text())
    out = Path(args.out).expanduser()
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} exists and is not empty")
    plan = {Path(cfg["checkpoint"]): "checkpoint/best.pt"}
    for f in CACHE_FILES:
        plan[Path(cfg["cache_root"]) / "train" / f] = f"cache/experiment_345_seed42/train/{f}"
    if not args.no_database:
        for f in DB_FILES:
            plan[Path(cfg["database"]) / f] = f"database/{f}"
    for src in plan:
        if not src.is_file():
            raise SystemExit(f"missing {src}")
    manifest = dict(model="stroke3 Transformer 6L/4H/d128 (Kaggle ablation run L6_H4_D128, best.pt, epoch 10)",
                    checkpoint_sha256=file_sha256(cfg["checkpoint"]), includes_database=not args.no_database,
                    splits_included=["train"], files={})
    for src, rel in plan.items():
        dst = out / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src.resolve(), dst)
        manifest["files"][rel] = dict(bytes=dst.stat().st_size, sha256=file_sha256(dst))
        print(f"  {rel}  {dst.stat().st_size / 1e6:,.1f} MB", flush=True)
    if not args.no_database:
        meta = json.loads((out / "database/meta.json").read_text())
        if meta["model"]["checkpoint_sha256"] != manifest["checkpoint_sha256"]:
            raise SystemExit("database was built from a different checkpoint")
    (out / "MANIFEST.json").write_text(json.dumps(manifest, indent=2) + "\n")
    total = sum(v["bytes"] for v in manifest["files"].values())
    print(f"bundle written: {out}  ({total / 1e9:.2f} GB)")


def verify(args):
    root = Path(args.bundle).expanduser()
    manifest = json.loads((root / "MANIFEST.json").read_text())
    bad = []
    for rel, v in manifest["files"].items():
        p = root / rel
        if not p.is_file() or p.stat().st_size != v["bytes"] or file_sha256(p) != v["sha256"]:
            bad.append(rel)
        print(("OK   " if rel not in bad else "BAD  ") + rel, flush=True)
    if bad:
        raise SystemExit(f"{len(bad)} file(s) missing or corrupted: {bad}")
    print("bundle verified; checkpoint sha256", manifest["checkpoint_sha256"][:16], "...")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("pack"); p.add_argument("--config", default="configs/retrieval_backend.json")
    p.add_argument("--out", required=True); p.add_argument("--no-database", action="store_true")
    v = sub.add_parser("verify"); v.add_argument("--bundle", required=True)
    args = ap.parse_args()
    pack(args) if args.cmd == "pack" else verify(args)


if __name__ == "__main__":
    main()
