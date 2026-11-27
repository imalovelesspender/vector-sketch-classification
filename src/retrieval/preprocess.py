"""Convert a live drawing into the model's stroke-3 input.

Training data (Sketch-RNN ``.full.npz``, preprocess.ipynb v2):
  * stroke-3 rows ``[dx, dy, pen_up]``; ``pen_up=1`` on the last point of each stroke;
    the first absolute point is dropped (Sketch-RNN ``lines_to_strokes`` convention),
    so a drawing with N points has N-1 rows;
  * strokes were simplified with Ramer-Douglas-Peucker (epsilon 2.0) on the original
    canvas-pixel coordinates (median bounding box ~300-425 px);
  * ``uniform_scale``: longest bounding-box side -> 1 (aspect ratio kept);
  * dx, dy divided by the training-fit scale 0.12035210854952101; pen flags unchanged;
  * sketches longer than 250 rows were excluded (the model has 250 positions).

``uniform_scale`` is not re-implemented: it is executed from Sihui's preprocessing
cell, embedded verbatim and hash-checked in kaggle/transformer_ablation_kaggle.ipynb
(the same source the Kaggle data rebuild used).

For live drawings we first resize the drawing so its longest side is 340 px (the
median of the training sketches we measured), then apply RDP epsilon 2.0, so the
point density is close to the training data. If the result is still longer than the
model's max length, epsilon is increased until it fits (reported in ``info``).
"""
from __future__ import annotations

import base64
import hashlib
import json
import re
from pathlib import Path

import numpy as np

from .data import COORDINATE_SCALE
from .models import REPO

KAGGLE_NOTEBOOK = REPO / "kaggle/transformer_ablation_kaggle.ipynb"
PREP7_SHA256 = "c55188a04376ea7800a121d62d04298f4ef316482523e35dbe4247ea1c0ec980"
REFERENCE_EXTENT = 340.0
RDP_EPSILON = 2.0

_uniform_scale = None


def _load_uniform_scale():
    global _uniform_scale
    if _uniform_scale is None:
        nb = json.loads(KAGGLE_NOTEBOOK.read_text(encoding="utf-8"))
        cell = next("".join(c["source"]) for c in nb["cells"] if "EMBEDDED = json.loads" in "".join(c["source"]))
        blob = re.search(r'b64decode\(\n"([A-Za-z0-9+/=\n]+)"\n\)', cell).group(1)
        embedded = json.loads(base64.b64decode(blob.replace("\n", "")).decode())
        p7 = embedded["cells"]["prep7"]
        if hashlib.sha256(p7.encode()).hexdigest() != PREP7_SHA256:
            raise RuntimeError("Embedded preprocessing cell hash mismatch")
        ns = {"np": np}
        # Same slice the Kaggle notebook executes.
        exec(compile(p7[p7.index("def uniform_scale"):p7.index("# Geometrically identical")],
                     "preprocess.ipynb#cell7", "exec"), ns)
        _uniform_scale = ns["uniform_scale"]
    return _uniform_scale


class SketchInputError(ValueError):
    pass


def normalize_stroke3(stroke3: np.ndarray) -> np.ndarray:
    """Raw-unit stroke-3 (e.g. a Sketch-RNN archive row) -> model space (uniform_scale, / scale)."""
    s = np.asarray(stroke3, dtype=np.float32)
    if s.ndim != 2 or s.shape[1] != 3 or len(s) == 0:
        raise SketchInputError("stroke-3 must be a non-empty [T,3] array")
    out = _load_uniform_scale()(s, np.array([0, len(s)], dtype=np.int64))
    out[:, :2] /= COORDINATE_SCALE
    return out.astype(np.float32)


def rdp(points: np.ndarray, epsilon: float) -> np.ndarray:
    """Ramer-Douglas-Peucker polyline simplification (iterative, keeps endpoints)."""
    n = len(points)
    if n < 3 or epsilon <= 0:
        return points
    keep = np.zeros(n, dtype=bool)
    keep[0] = keep[-1] = True
    stack = [(0, n - 1)]
    while stack:
        a, b = stack.pop()
        if b <= a + 1:
            continue
        p, q = points[a], points[b]
        seg = points[a + 1:b]
        d = q - p
        norm = float(np.hypot(*d))
        if norm == 0:
            dist = np.hypot(*(seg - p).T)
        else:
            dist = np.abs(d[0] * (seg[:, 1] - p[1]) - d[1] * (seg[:, 0] - p[0])) / norm
        i = int(np.argmax(dist))
        if dist[i] > epsilon:
            m = a + 1 + i
            keep[m] = True
            stack += [(a, m), (m, b)]
    return points[keep]


def parse_strokes(strokes, fmt: str = "points") -> list[np.ndarray]:
    """``points``: [[[x,y],...], ...]; ``quickdraw``: [[[x...],[y...]], ...] (QuickDraw ndjson)."""
    if not isinstance(strokes, (list, tuple)) or len(strokes) == 0:
        raise SketchInputError("strokes must be a non-empty list")
    out = []
    for k, s in enumerate(strokes):
        if fmt == "quickdraw":
            if len(s) < 2 or len(s[0]) != len(s[1]):
                raise SketchInputError(f"stroke {k}: expected [[x...],[y...]] with equal lengths")
            arr = np.stack([np.asarray(s[0], float), np.asarray(s[1], float)], axis=1)
        elif fmt == "points":
            arr = np.asarray(s, dtype=float).reshape(-1, 2) if len(s) else np.zeros((0, 2))
            if len(s) and np.asarray(s, dtype=float).shape[-1] != 2:
                raise SketchInputError(f"stroke {k}: expected a list of [x, y] points")
        else:
            raise SketchInputError(f"unknown format {fmt!r}")
        if not np.isfinite(arr).all():
            raise SketchInputError(f"stroke {k}: non-finite coordinates")
        if len(arr):
            out.append(arr)
    if not out:
        raise SketchInputError("drawing has no points")
    return out


def strokes_to_stroke3(strokes: list[np.ndarray], max_length: int = 250,
                       reference_extent: float = REFERENCE_EXTENT, epsilon: float = RDP_EPSILON):
    """Absolute canvas strokes -> (model-space stroke-3 [T,3] float32, info dict)."""
    allpts = np.concatenate(strokes)
    lo, hi = allpts.min(0), allpts.max(0)
    extent = float((hi - lo).max())
    factor = reference_extent / extent if extent > 0 else 1.0
    resized = [(s - lo) * factor for s in strokes]
    eps = epsilon
    for _ in range(40):
        simp = [rdp(s, eps) for s in resized]
        rows = []
        for s in simp:
            pen = np.zeros(len(s)); pen[-1] = 1
            rows.append(np.column_stack([s, pen]))
        absolute = np.concatenate(rows)
        if len(absolute) - 1 <= max_length:
            break
        eps *= 1.5
    else:
        raise SketchInputError("drawing could not be simplified to the model's max length")
    if len(absolute) < 2:
        raise SketchInputError("drawing needs at least two points")
    s3 = absolute[1:].copy()
    s3[:, :2] = absolute[1:, :2] - absolute[:-1, :2]
    info = dict(input_points=int(len(allpts)), input_strokes=len(strokes), rdp_epsilon=eps,
                resize_factor=factor, sequence_length=int(len(s3)))
    return normalize_stroke3(s3), info


def stroke3_to_polylines(stroke3: np.ndarray, normalize_unit: bool = True) -> list[list[list[float]]]:
    """Model-space stroke-3 -> absolute polylines for drawing (first dropped point = origin).

    With ``normalize_unit`` the drawing is translated/scaled into [0,1] x [0,1]
    (longest side 1, top-left at 0), y pointing down like a canvas.
    """
    s = np.asarray(stroke3, dtype=np.float64)
    xy = np.vstack([[0.0, 0.0], np.cumsum(s[:, :2], axis=0)])
    pen = np.concatenate([[0.0], s[:, 2]])
    if normalize_unit:
        lo = xy.min(0)
        ext = float((xy.max(0) - lo).max()) or 1.0
        xy = (xy - lo) / ext
    lines, cur = [], []
    for i in range(len(xy)):
        cur.append([round(float(xy[i, 0]), 4), round(float(xy[i, 1]), 4)])
        if pen[i] == 1:
            lines.append(cur); cur = []
    if cur:
        lines.append(cur)
    return lines


def prepare_input(payload: dict, max_length: int = 250):
    """API payload -> (model-space stroke-3, info). See docs/RETRIEVAL_BACKEND.md."""
    fmt = payload.get("format", "points")
    if fmt == "stroke3":
        s = np.asarray(payload["strokes"], dtype=np.float32)
        if s.ndim != 2 or s.shape[1] != 3 or len(s) == 0:
            raise SketchInputError("stroke3 input must be a non-empty [[dx, dy, pen], ...] list")
        if not np.isfinite(s).all() or not np.isin(s[:, 2], [0, 1]).all():
            raise SketchInputError("stroke3: non-finite values or pen flag not 0/1")
        if not payload.get("normalized", True):
            s = normalize_stroke3(s)
        if len(s) > max_length:
            raise SketchInputError(f"stroke3 input longer than {max_length} rows")
        return s, dict(sequence_length=int(len(s)), format="stroke3")
    s3, info = strokes_to_stroke3(parse_strokes(payload["strokes"], fmt), max_length=max_length)
    info["format"] = fmt
    return s3, info
