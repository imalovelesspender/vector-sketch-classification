"""Model-agnostic encoder loading for the retrieval backend.

Every backend model is wrapped as a ``SketchModel`` that exposes

    embed(strokes [B,T,3] float32, lengths [B] int64) -> [B, D] embedding
    classify_from_embedding(embedding [B, D])          -> [B, C] logits

``embed`` is the encoder output *before* the classification head; for the
stroke-3 Transformer this is LayerNorm(CLS) of the last block, exactly what
``SketchClassifier.embed`` returns. Retrieval uses the L2-normalised version.

Code reuse: the Transformer definition is NOT re-implemented here. It is
executed from the archived notebook cell that trained every Kaggle ablation run
(notebooks/archive/transformer_stroke3_local_completed_10epochs.ipynb, cell 7)
after checking the SHA-256 of that cell, the same hash the ablation runner and
Kaggle notebook check. So a checkpoint from any of those runs loads with
strict=True into the identical module.

To plug in another model (e.g. the final selected architecture or an LSTM),
write a builder ``f(checkpoint_dict) -> nn.Module`` whose module has
``embed(strokes, lengths)`` and ``head``, and register it in ``BUILDERS``.
"""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import torch
from torch import nn
from torch.nn import functional as F

REPO = Path(__file__).resolve().parents[2]
ARCHIVED_NOTEBOOK = REPO / "notebooks/archive/transformer_stroke3_local_completed_10epochs.ipynb"
MODEL_CELL_INDEX = 7
MODEL_CELL_SHA256 = "68dbf09a2572444db4a86c5f451b8d9733d786c974d48b9ae3c7504cd23a94b7"
TRANSFORMER_KEYS = ("dim", "heads", "layers", "ff_dim", "dropout", "max_length")


def file_sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _transformer_namespace() -> dict:
    """Exec the hash-checked model cell and return its namespace (definitions only)."""
    nb = json.loads(ARCHIVED_NOTEBOOK.read_text(encoding="utf-8"))
    src = "".join(nb["cells"][MODEL_CELL_INDEX]["source"])
    got = hashlib.sha256(src.encode()).hexdigest()
    if got != MODEL_CELL_SHA256:
        raise RuntimeError(f"Archived model cell hash mismatch: {got}")
    # The cell ends by building a model from the notebook's global CFG and printing it.
    # Only the class definitions are needed; stop before the notebook-global part.
    cut = src.index("MODEL_CFG = ")
    ns = {"__name__": "archived_stroke3_transformer", "torch": torch, "nn": nn, "F": F, "math": math}
    exec(compile(src[:cut], f"{ARCHIVED_NOTEBOOK.name}#cell{MODEL_CELL_INDEX}", "exec"), ns)
    return ns


_NS_CACHE: dict | None = None


def build_stroke3_transformer(ckpt: dict) -> nn.Module:
    global _NS_CACHE
    if _NS_CACHE is None:
        _NS_CACHE = _transformer_namespace()
    cfg = ckpt["config"]
    num_classes = ckpt["model_state"]["head.weight"].shape[0]
    model = _NS_CACHE["SketchClassifier"](num_classes, **{k: cfg[k] for k in TRANSFORMER_KEYS})
    model.load_state_dict(ckpt["model_state"], strict=True)
    return model


# name -> builder(checkpoint_dict) -> nn.Module with .embed(strokes, lengths) and .head
BUILDERS: dict[str, Callable[[dict], nn.Module]] = {
    "stroke3_transformer": build_stroke3_transformer,
}


def infer_architecture(ckpt: dict) -> str:
    if "architecture" in ckpt:
        return ckpt["architecture"]
    cfg = ckpt.get("config", {})
    if all(k in cfg for k in TRANSFORMER_KEYS) and "encoder.cls" in ckpt.get("model_state", {}):
        return "stroke3_transformer"
    raise ValueError("Cannot infer architecture; pass architecture= explicitly.")


def load_checkpoint(path: str | Path) -> dict:
    # Checkpoints from train_local() also hold RNG states (numpy arrays), which the
    # weights_only unpickler rejects. Only load checkpoints you produced yourself.
    return torch.load(Path(path), map_location="cpu", weights_only=False)


def pick_device(name: str = "auto") -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


@dataclass
class SketchModel:
    module: nn.Module
    architecture: str
    checkpoint_path: str
    checkpoint_sha256: str
    config: dict
    device: torch.device
    max_length: int
    embedding_dim: int
    num_classes: int
    extra: dict = field(default_factory=dict)

    @torch.inference_mode()
    def embed(self, strokes: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        return self.module.embed(strokes.to(self.device), lengths.to(self.device)).float()

    @torch.inference_mode()
    def classify_from_embedding(self, emb: torch.Tensor) -> torch.Tensor:
        return self.module.head(emb.to(self.device)).float()

    def describe(self) -> dict:
        return dict(architecture=self.architecture, checkpoint=self.checkpoint_path,
                    checkpoint_sha256=self.checkpoint_sha256, config=self.config,
                    embedding_dim=self.embedding_dim, num_classes=self.num_classes,
                    max_length=self.max_length, device=str(self.device), **self.extra)


def load_model(checkpoint: str | Path, architecture: str | None = None, device: str = "auto") -> SketchModel:
    ckpt = load_checkpoint(checkpoint)
    arch = architecture or infer_architecture(ckpt)
    if arch not in BUILDERS:
        raise KeyError(f"Unknown architecture {arch!r}; registered: {sorted(BUILDERS)}")
    module = BUILDERS[arch](ckpt).eval()
    dev = pick_device(device)
    module.to(dev)
    cfg = dict(ckpt.get("config", {}))
    emb_dim = int(getattr(module.encoder, "embedding_dim", module.head.in_features))
    extra = {k: ckpt[k] for k in ("epoch", "best_acc") if k in ckpt}
    return SketchModel(module=module, architecture=arch, checkpoint_path=str(Path(checkpoint).resolve()),
                       checkpoint_sha256=file_sha256(checkpoint), config=cfg, device=dev,
                       max_length=int(cfg.get("max_length", 250)), embedding_dim=emb_dim,
                       num_classes=int(module.head.out_features), extra=extra)
