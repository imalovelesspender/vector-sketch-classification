#!/usr/bin/env python
"""Build the searchable QuickDraw embedding database from the training split.

    python scripts/build_embedding_db.py \
        --checkpoint <run>/best.pt --cache-root <dir>/data/experiment_345_seed42 \
        --out results/retrieval/db_L6_H4_D128 [--per-class 5000] [--device auto]

Only the TRAIN split is indexed, so validation/test queries are never in the
database. Works for any checkpoint whose architecture is registered in
src/retrieval/models.py (model-agnostic); rebuild the database whenever the
checkpoint changes.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.retrieval.database import build_database  # noqa: E402
from src.retrieval.models import load_model  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--architecture", default=None)
    ap.add_argument("--cache-root", required=True)
    ap.add_argument("--split", default="train", choices=["train"])
    ap.add_argument("--per-class", type=int, default=None, help="first N sketches per class (default: all)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--batch-size", type=int, default=512)
    args = ap.parse_args()

    model = load_model(args.checkpoint, architecture=args.architecture, device=args.device)
    build_database(model, args.cache_root, args.out, split_name=args.split, per_class=args.per_class,
                   batch_size=args.batch_size, verify=True)


if __name__ == "__main__":
    main()
