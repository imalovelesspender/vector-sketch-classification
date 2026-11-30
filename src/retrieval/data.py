"""Reader for the verified 345-class point-based cache (data/experiment_345_seed42).

Reuses the archived notebook's ``CachedSplit`` (cell 5, hash-checked) instead of a
new reader, so batches are padded exactly as during training. The cache is the
one built and verified by the Kaggle ablation notebook (train + valid only; the
Kaggle notebook never builds or loads the test split).
"""
from __future__ import annotations

import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from .models import ARCHIVED_NOTEBOOK

CACHE_CELL_INDEX = 5
CACHE_CELL_SHA256 = "ad088d6b4461d0b160344bf7e1d0a328b63dc97cbef3cbe056426f54cc516809"
# Ordered sample-ID hashes of the BiLSTM-baseline / Transformer-ablation splits.
EXPECTED_IDS_SHA256 = {
    "train": "67e6b8afdbd1d09ece950dd56fa1f03e1495aa12423763a3e6baf9165552bf0b",
    "valid": "97160becfbfc1101c3a212d64ff5b57d3ce90b337091de026a7a0565e4e21da7",
}
# Anson's held-out test selection (500/class, seed 42; test_data_manifest.json on anson/sketch-web-demo).
EXPECTED_IDS_NPY_SHA256 = {"test": "2aa0f7c83039238db95d23bc7d8a646aec88a3ea934169607e189b01a9eb2fd7"}
COORDINATE_SCALE = 0.12035210854952101  # Sihui's training-fit std (preprocess.ipynb v2)


def _cached_split_class(cache_root: Path):
    nb = json.loads(ARCHIVED_NOTEBOOK.read_text(encoding="utf-8"))
    src = "".join(nb["cells"][CACHE_CELL_INDEX]["source"])
    got = hashlib.sha256(src.encode()).hexdigest()
    if got != CACHE_CELL_SHA256:
        raise RuntimeError(f"Archived CachedSplit cell hash mismatch: {got}")
    cut = src.index("train_data, valid_data =")
    ns = {"np": np, "torch": torch, "CACHE": Path(cache_root), "DEVICE": torch.device("cpu")}
    exec(compile(src[:cut], f"{ARCHIVED_NOTEBOOK.name}#cell{CACHE_CELL_INDEX}", "exec"), ns)
    return ns["CachedSplit"]


def read_ids(folder: Path) -> list[str]:
    with gzip.open(folder / "sample_ids.txt.gz", "rt", encoding="utf-8") as f:
        return f.read().splitlines()


def ids_json_sha256(ids: list[str]) -> str:
    # Same convention as the Kaggle notebook: sha256 of json.dumps(list) of the ordered IDs.
    return hashlib.sha256(json.dumps(ids).encode()).hexdigest()


def open_split(cache_root: str | Path, split: str, verify: bool = True):
    """Return (CachedSplit, ids, metadata). ``verify`` checks IDs/labels against the expected hashes."""
    cache_root = Path(cache_root)
    folder = cache_root / split
    data = _cached_split_class(cache_root)(split)
    if (folder / "metadata.json").is_file():
        meta = json.loads((folder / "metadata.json").read_text(encoding="utf-8"))
        ids = read_ids(folder)
    else:
        manifest = json.loads((cache_root / "manifest.json").read_text(encoding="utf-8"))
        if manifest.get("input_columns") != ["dx", "dy", "pen_up", "centered_x", "centered_y"]:
            raise ValueError("Unsupported rebuilt cache feature layout")
        if data.points.ndim != 2 or data.points.shape[1] != 5:
            raise ValueError("The rebuilt cache must contain five columns")
        ids = np.load(folder / "ids.npy", mmap_mode="r", allow_pickle=False).tolist()
        meta = dict(
            categories=manifest["categories"], coordinate_scale=manifest["coordinate_scale"],
            sample_ids_json_sha256=EXPECTED_IDS_SHA256.get(split) or ids_json_sha256(ids),
        )
        if verify and split in EXPECTED_IDS_NPY_SHA256:
            h = hashlib.sha256((folder / "ids.npy").read_bytes()).hexdigest()
            if h != EXPECTED_IDS_NPY_SHA256[split]:
                raise ValueError(f"{split}: ids.npy is not Anson's 500-per-class test selection")
    if len(ids) != len(data):
        raise ValueError(f"{split}: {len(ids)} ids vs {len(data)} samples")
    if verify:
        if split in EXPECTED_IDS_SHA256 and meta.get("sample_ids_json_sha256") != EXPECTED_IDS_SHA256[split]:
            raise ValueError(f"{split}: metadata sample-ID hash is not the verified ablation split")
        if ids_json_sha256(ids) != meta["sample_ids_json_sha256"]:
            raise ValueError(f"{split}: sample_ids.txt.gz does not match metadata hash")
        cats = meta["categories"]
        labels = np.asarray(data.labels)
        bad = [i for i in range(0, len(ids), 997) if not ids[i].startswith(cats[int(labels[i])] + "/")]
        if bad:
            raise ValueError(f"{split}: IDs and labels disagree, e.g. index {bad[0]}")
    return data, ids, meta


def length_sorted_batches(lengths: np.ndarray, indices: np.ndarray, batch_size: int):
    """Yield index batches grouped by similar length (less padding; order restored by caller)."""
    order = indices[np.argsort(lengths[indices], kind="stable")]
    for s in range(0, len(order), batch_size):
        yield order[s:s + batch_size]
