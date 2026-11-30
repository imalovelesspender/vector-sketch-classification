"""Searchable embedding database + retrieval/prediction service.

Database layout (one directory, built by scripts/build_embedding_db.py):
    embeddings.npy   float32 [N, D], L2-normalised encoder embeddings
    labels.npy       int64   [N]
    ids.txt.gz       N sample IDs ("<category>/full/train/<row>"), same order
    meta.json        model + checkpoint SHA-256, cache path, split, counts, build info

The database is tied to the checkpoint that produced it: the service refuses to
pair a database with a different checkpoint (embeddings would be meaningless).
Search is exact (brute-force) cosine similarity = dot product of unit vectors.
"""
from __future__ import annotations

import gzip
import json
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .data import ids_json_sha256, length_sorted_batches, open_split
from .models import SketchModel, load_model
from .preprocess import prepare_input, stroke3_to_polylines


def embed_split(model: SketchModel, split, indices: np.ndarray, batch_size: int = 512,
                log_every: int = 0) -> np.ndarray:
    """Raw (un-normalised) embeddings for ``indices`` of a CachedSplit, in the given order."""
    out = np.empty((len(indices), model.embedding_dim), dtype=np.float32)
    indices = np.asarray(indices, dtype=np.int64)
    identity = len(indices) == len(split) and np.array_equal(indices, np.arange(len(split)))
    pos = None if identity else {int(j): i for i, j in enumerate(indices)}
    done, t0 = 0, time.perf_counter()
    for b in length_sorted_batches(split.lengths, np.asarray(indices), batch_size):
        x, lengths, _ = split.batch(b)
        emb = model.embed(x, lengths).cpu().numpy()
        rows = b if pos is None else np.fromiter((pos[int(j)] for j in b), dtype=np.int64, count=len(b))
        out[rows] = emb
        done += len(b)
        if log_every and (done // batch_size) % log_every == 0:
            r = done / (time.perf_counter() - t0)
            print(f"  embedded {done:,}/{len(indices):,} ({r:,.0f}/s)", flush=True)
    return out


def l2_normalize(x: np.ndarray) -> np.ndarray:
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


def build_database(model: SketchModel, cache_root, out, split_name: str = "train", per_class: int | None = None,
                   batch_size: int = 512, verify: bool = True) -> dict:
    """Embed a cache split (train only by design) and write the database directory."""
    if split_name != "train":
        raise ValueError("the retrieval database indexes the train split only")
    out = Path(out)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"{out} exists and is not empty")
    split, ids, meta = open_split(cache_root, split_name, verify=verify)
    if model.classes is not None and model.classes != meta["categories"]:
        raise ValueError("Checkpoint class order does not match the training cache")
    if model.architecture == "geometry5_transformer":
        if not np.isclose(meta["coordinate_scale"], model.extra["coordinate_scale"], rtol=1e-12, atol=0):
            raise ValueError("Checkpoint coordinate scale does not match the training cache")
    out.mkdir(parents=True, exist_ok=True)
    labels = np.asarray(split.labels)
    if per_class:
        idx = np.concatenate([np.flatnonzero(labels == c)[:per_class] for c in range(len(meta["categories"]))])
    else:
        idx = np.arange(len(split))
    print(f"model {model.architecture} {model.config} on {model.device}; indexing {len(idx):,} {split_name} sketches",
          flush=True)
    t0 = time.perf_counter()
    emb = l2_normalize(embed_split(model, split, idx, batch_size, log_every=500))
    secs = time.perf_counter() - t0
    sel_ids = [ids[i] for i in idx]
    np.save(out / "embeddings.npy", emb.astype(np.float32))
    np.save(out / "labels.npy", labels[idx].astype(np.int64))
    np.save(out / "cache_indices.npy", idx.astype(np.int64))
    with gzip.open(out / "ids.txt.gz", "wt", encoding="utf-8") as f:
        f.write("".join(s + "\n" for s in sel_ids))
    db_meta = dict(
        size=int(len(idx)), embedding_dim=int(emb.shape[1]), normalized=True, similarity="cosine",
        split=split_name, per_class=per_class, categories=meta["categories"],
        cache_root=str(Path(cache_root).resolve()), cache_split_ids_sha256=meta.get("sample_ids_json_sha256"),
        db_ids_sha256=ids_json_sha256(sel_ids), model=model.describe(),
        built_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"), embed_seconds=round(secs, 1),
        verified_cache=verify,
    )
    (out / "meta.json").write_text(json.dumps(db_meta, indent=2) + "\n", encoding="utf-8")
    print(f"done: {len(idx):,} x {emb.shape[1]} in {secs:.0f}s ({len(idx) / max(secs, 1e-9):,.0f} sketches/s) -> {out}")
    return db_meta


class EmbeddingDatabase:
    def __init__(self, root: str | Path, device: str | torch.device = "cpu"):
        self.root = Path(root)
        self.meta = json.loads((self.root / "meta.json").read_text(encoding="utf-8"))
        emb = np.load(self.root / "embeddings.npy")
        self.labels = np.load(self.root / "labels.npy")
        with gzip.open(self.root / "ids.txt.gz", "rt", encoding="utf-8") as f:
            self.ids = f.read().splitlines()
        if not (len(emb) == len(self.labels) == len(self.ids) == self.meta["size"]):
            raise ValueError("database files disagree in size")
        self.categories = self.meta["categories"]
        self.device = torch.device(device)
        self.emb = torch.from_numpy(emb).to(self.device)
        self.id_to_index = {s: i for i, s in enumerate(self.ids)}
        ci = self.root / "cache_indices.npy"
        self.cache_indices = np.load(ci) if ci.is_file() else np.arange(len(self.ids))

    def __len__(self):
        return len(self.ids)

    @torch.inference_mode()
    def search(self, queries: torch.Tensor, k: int, exclude: list[set[int]] | None = None):
        """queries [B,D] (any norm) -> (indices [B,k], similarities [B,k]) sorted by similarity."""
        q = F.normalize(queries.float().to(self.device), dim=1)
        extra = max((len(e) for e in exclude), default=0) if exclude else 0
        sims, idx = torch.topk(q @ self.emb.T, k + extra, dim=1)
        sims, idx = sims.cpu().numpy(), idx.cpu().numpy()
        if not extra:
            return idx, sims
        out_i = np.empty((len(q), k), dtype=np.int64); out_s = np.empty((len(q), k), dtype=np.float32)
        for r in range(len(q)):
            keep = [c for c in range(idx.shape[1]) if idx[r, c] not in exclude[r]][:k]
            out_i[r], out_s[r] = idx[r, keep], sims[r, keep]
        return out_i, out_s


def knn_vote(neighbor_labels: np.ndarray, neighbor_sims: np.ndarray, num_classes: int,
             k: int, temperature: float | None) -> np.ndarray:
    """Class distribution [B,C] from the first k neighbours.

    temperature=None: plain majority vote; otherwise weights softmax(sim / temperature).
    """
    lab, sim = neighbor_labels[:, :k], neighbor_sims[:, :k].astype(np.float64)
    if temperature is None:
        w = np.ones_like(sim)
    else:
        w = np.exp((sim - sim.max(1, keepdims=True)) / temperature)
    dist = np.zeros((len(lab), num_classes))
    np.add.at(dist, (np.repeat(np.arange(len(lab)), lab.shape[1]), lab.ravel()), w.ravel())
    return dist / dist.sum(1, keepdims=True)


@dataclass
class PredictionSettings:
    knn_k: int = 10
    knn_temperature: float | None = 0.05
    fusion_alpha: float = 0.5      # fused = (1-alpha) * softmax(classifier) + alpha * kNN
    default_method: str = "fused"  # which prediction "label" reports: classifier | knn | fused

    @classmethod
    def from_file(cls, path: str | Path | None):
        if not path or not Path(path).is_file():
            return cls()
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(**{k: d[k] for k in cls.__dataclass_fields__ if k in d})


def topn(dist: np.ndarray, categories: list[str], n: int = 5) -> list[dict]:
    order = np.argsort(-dist)[:n]
    return [dict(label=categories[i], class_index=int(i), score=round(float(dist[i]), 6)) for i in order]


class RetrievalService:
    """Everything the API needs: preprocess -> embed -> search / classify / vote."""

    def __init__(self, checkpoint: str, database: str, cache_root: str | None = None,
                 device: str = "auto", db_device: str | None = None, settings: PredictionSettings | None = None,
                 architecture: str | None = None):
        self.model = load_model(checkpoint, architecture=architecture, device=device)
        self.db = EmbeddingDatabase(database, device=db_device or self.model.device)
        if self.db.meta["model"]["checkpoint_sha256"] != self.model.checkpoint_sha256:
            raise ValueError("database was built with a different checkpoint; rebuild it "
                             f"(db {self.db.meta['model']['checkpoint_sha256'][:12]} vs "
                             f"model {self.model.checkpoint_sha256[:12]})")
        if self.model.num_classes != len(self.db.categories):
            raise ValueError("classifier classes and database categories differ")
        if self.model.classes is not None and self.model.classes != self.db.categories:
            raise ValueError("classifier class order and database categories differ")
        self.settings = settings or PredictionSettings()
        root = cache_root or self.db.meta.get("cache_root")
        self.split = None
        if root and Path(root, self.db.meta["split"], "points.npy").is_file():
            self.split, _, _ = open_split(root, self.db.meta["split"], verify=False)

    # -- core -------------------------------------------------------------------------
    def encode(self, payload: dict):
        s3, info = prepare_input(payload, max_length=self.model.max_length)
        x = torch.from_numpy(s3)[None]
        lengths = torch.tensor([len(s3)], dtype=torch.long)
        return self.model.embed(x, lengths), s3, info

    def sketch_polylines(self, index: int):
        if self.split is None:
            return None
        j = int(self.db.cache_indices[index])
        a, b = self.split.offsets[j], self.split.offsets[j + 1]
        return stroke3_to_polylines(np.asarray(self.split.points[a:b, :3]))

    def sketch_stroke3(self, index: int):
        """Model-space stroke-3 rows of a database sketch (what Anson's frontend renders)."""
        if self.split is None:
            return None
        j = int(self.db.cache_indices[index])
        a, b = self.split.offsets[j], self.split.offsets[j + 1]
        return np.asarray(self.split.points[a:b, :3]).round(5).tolist()

    def _exclude(self, exclude_ids):
        return {self.db.id_to_index[s] for s in (exclude_ids or []) if s in self.db.id_to_index}

    def _results(self, idx, sims, include_strokes):
        results = []
        for rank, (i, s) in enumerate(zip(idx, sims), 1):
            r = dict(rank=rank, id=self.db.ids[i], db_index=int(i), label=self.db.categories[int(self.db.labels[i])],
                     class_index=int(self.db.labels[i]), similarity=round(float(s), 6))
            if include_strokes:
                r["strokes"] = self.sketch_polylines(int(i))
            results.append(r)
        return results

    def _prediction(self, emb, idx, sims, top_n):
        st = self.settings
        probs = torch.softmax(self.model.classify_from_embedding(emb), dim=1).cpu().numpy()[0]
        knn = knn_vote(self.db.labels[idx[None, :st.knn_k]], sims[None, :st.knn_k], len(self.db.categories),
                       st.knn_k, st.knn_temperature)[0]
        fused = (1 - st.fusion_alpha) * probs + st.fusion_alpha * knn
        cats = self.db.categories
        out = dict(classifier=topn(probs, cats, top_n), knn=topn(knn, cats, top_n), fused=topn(fused, cats, top_n))
        out["method"] = st.default_method
        out["label"] = out[st.default_method][0]["label"]
        return out

    def retrieve(self, emb, k: int = 5, exclude_ids=None, include_strokes: bool = True):
        idx, sims = self.db.search(emb, k, exclude=[self._exclude(exclude_ids)])
        return self._results(idx[0], sims[0], include_strokes)

    def predict(self, emb, top_n: int = 5, exclude_ids=None):
        idx, sims = self.db.search(emb, self.settings.knn_k, exclude=[self._exclude(exclude_ids)])
        return self._prediction(emb, idx[0], sims[0], top_n)

    def query(self, emb, k: int = 5, top_n: int = 5, exclude_ids=None, include_strokes: bool = True):
        """Prediction + top-k neighbours from ONE database search."""
        n = max(k, self.settings.knn_k)
        idx, sims = self.db.search(emb, n, exclude=[self._exclude(exclude_ids)])
        return self._prediction(emb, idx[0], sims[0], top_n), self._results(idx[0][:k], sims[0][:k], include_strokes)

    def info(self):
        return dict(model=self.model.describe(), database={k: v for k, v in self.db.meta.items() if k != "categories"},
                    settings=self.settings.__dict__, sketches_available=self.split is not None)
