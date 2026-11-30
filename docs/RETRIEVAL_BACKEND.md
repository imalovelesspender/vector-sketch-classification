# Sketch retrieval backend (FastAPI)

> Geometry5 fallback demo, verified results, model switching and report/W&B export: see `docs/GEOMETRY5_DEMO_RUNBOOK.md`.

Owner: Mae Cui. Branch `mae/retrieval-backend`. Frontend integration: Anson Wang.

A drawing goes in. The backend returns:

1. the **top-5 most similar QuickDraw training sketches** (cosine similarity of encoder
   embeddings), with their strokes so the frontend can draw them;
2. a **label prediction** from the classifier head, from kNN voting over the retrieved
   neighbours, and from a fusion of the two.

```
canvas strokes (px)
  -> preprocess: resize longest side to 340 px, RDP eps 2.0, stroke-3 deltas,
     uniform_scale (longest side 1), / 0.12035 (train-fit scale)   src/retrieval/preprocess.py
  -> encoder (stroke-3 Transformer, LayerNorm(CLS))  -> embedding [128]   src/retrieval/models.py
       |-> classification head -> softmax                    ("classifier")
       '-> L2-normalise -> exact cosine search over 1,725,000 train embeddings
              -> top-k neighbours                            ("results")
              -> similarity-weighted kNN vote                ("knn")
  fused = (1 - alpha) * classifier + alpha * knn             ("fused")
```

Provisional model: the 6-layer / 4-head / d_model 128 stroke-3 Transformer from the Kaggle
ablation run `L6_H4_D128` (`best.pt`, epoch 10, validation top-1 78.51% on Kaggle).
The database holds the **train** split only (5,000 sketches x 345 classes, the same verified
seed-42 subset used for training), so validation and test sketches are never in it.

Measured results are in [Evaluation](#evaluation) below.

---

## Quick start for Anson (frontend on `origin/retrieval-frontend`)

Your `frontend/app.py` already speaks a backend protocol; the server implements it as
**`POST /classify`**. Two steps:

1. Get the backend files (see [Sharing the checkpoint and database](#sharing-the-checkpoint-and-database))
   and start the server (see [Running the server](#running-the-server)).
2. In `configs/frontend.json` set
   ```json
   "backend": {"type": "http", "url": "http://127.0.0.1:8000/classify", "timeout": 10.0}
   ```
   (the default `.../predict` points at a different endpoint with another request schema).

Nothing else changes: your `preprocess()` (box 255, RDP 2, scale 0.12035...) output is sent as
`points`, and the reply has `predictions` and `neighbors` exactly as `frontend/backend.py`
documents, with neighbour `points` in normalised stroke-3 so `stroke3_to_lines()` draws them.
This path was tested end to end with your actual `preprocess.py` on 1,035 validation sketches
(results in [Verification against the real model](#verification-against-the-real-model-and-data)).

---

## Sharing the checkpoint and database

None of these files are in git (they are large, and `results/` is gitignored). Mae's Kaggle
notebook output is private, so teammates can't download it directly. Pick one:

**Option A (recommended): copy Mae's ready bundle, ~2.0 GB.** Mae runs once:

```bash
python scripts/package_backend_bundle.py pack --config configs/retrieval_backend.json \
  --out results/retrieval/bundle_L6_H4_D128
```

which writes

| bundle path | size | what |
|---|---|---|
| `checkpoint/best.pt` | 12.7 MB | 6L/4H/d128 checkpoint, SHA-256 `519c8be8a772...` |
| `cache/experiment_345_seed42/train/` | 1.11 GB | the 1.725M train sketches (neighbour strokes) |
| `database/` | 0.92 GB | 1.725M x 128 L2-normalised embeddings + labels + ids + meta |
| `MANIFEST.json` | | SHA-256 and size of every file |

Mae shares the folder by the team's usual private channel (CMU Box / Google Drive, or a
**private** Kaggle Dataset with teammates added as collaborators). It contains only train
sketches and model weights; no test data. Anson puts it at
`results/retrieval/bundle_L6_H4_D128/` in his clone and checks it:

```bash
python scripts/package_backend_bundle.py verify --bundle results/retrieval/bundle_L6_H4_D128
```

**Option B: smaller download, build the database yourself (~1.1 GB + 10 min CPU).** Mae packs
with `--no-database` (checkpoint + train cache only); Anson then builds the embeddings:

```bash
python scripts/build_embedding_db.py \
  --checkpoint results/retrieval/bundle_L6_H4_D128/checkpoint/best.pt \
  --cache-root results/retrieval/bundle_L6_H4_D128/cache/experiment_345_seed42 \
  --out results/retrieval/bundle_L6_H4_D128/database --device cpu
```

The build is deterministic: rebuilding on Mae's machine gave bit-identical embeddings (see
[Verification](#verification-against-the-real-model-and-data)).

**Option C: no download.** Mae runs the server and Anson's frontend calls it over the network
(`--host 0.0.0.0`, then `http://<mae-ip>:8000/classify`; same Wi-Fi or SSH tunnel
`ssh -L 8000:127.0.0.1:8000 <mae-host>`). Keep it off the public internet: there is no auth.

---

## Running the server

```bash
pip install -r requirements-backend.txt      # fastapi, uvicorn, httpx (+ numpy, torch)

# with a bundle (Option A/B):
RETRIEVAL_CONFIG=configs/retrieval_backend.bundle.json \
  uvicorn src.api.app:create_app --factory --host 127.0.0.1 --port 8000

# on Mae's machine (files under results/retrieval/, see configs/retrieval_backend.json):
RETRIEVAL_CONFIG=configs/retrieval_backend.json \
  uvicorn src.api.app:create_app --factory --host 127.0.0.1 --port 8000
```

Startup takes a few seconds (it loads ~880 MB of embeddings into memory). Check it with
`curl http://127.0.0.1:8000/health` (expect `"database_size": 1725000`); interactive docs
(Swagger) are at `http://127.0.0.1:8000/docs`.

Full check against the real model and data (needs the validation cache as well, i.e. Mae's
machine or the Kaggle output):

```bash
python scripts/verify_real_backend.py --url http://127.0.0.1:8000 \
  --cache-root results/retrieval/cache/experiment_345_seed42 \
  --checkpoint results/retrieval/checkpoints/L6_H4_D128/best.pt \
  --frontend-preprocess <path to Anson's frontend/preprocess.py>
```

Unit + API tests (synthetic data and a tiny random-init model, no checkpoint needed):

```bash
python -m unittest tests.test_retrieval_backend -v
```

### Rebuilding from scratch (Mae, or for a new model)

```bash
# 1. database from the train split (CPU, ~10 min on an M1 Pro)
python scripts/build_embedding_db.py \
  --checkpoint results/retrieval/checkpoints/L6_H4_D128/best.pt \
  --cache-root results/retrieval/cache/experiment_345_seed42 \
  --out results/retrieval/db_L6_H4_D128 --device cpu

# 2. evaluation on validation (~20 min); writes prediction_settings.json
#    (kNN k / temperature / fusion alpha) -> copy to docs/experiments/<run>/ and point the config at it
python scripts/evaluate_retrieval.py \
  --checkpoint results/retrieval/checkpoints/L6_H4_D128/best.pt \
  --database results/retrieval/db_L6_H4_D128 \
  --cache-root results/retrieval/cache/experiment_345_seed42 \
  --out results/retrieval/eval_L6_H4_D128
```

For a smaller/faster demo database use `--per-class 1000` in step 1 (345,000 sketches).

### Swapping in the final model (model-agnostic)

Nothing in the API depends on the architecture. To change models:

1. If it is another stroke-3 Transformer checkpoint from `train_local()` (any depth / heads /
   width), nothing to code: the architecture is read from `config` in the checkpoint.
   For a different architecture (e.g. an LSTM), add a builder to `BUILDERS` in
   `src/retrieval/models.py` returning a module with `embed(strokes, lengths) -> [B, D]` and
   a linear `head`.
2. Rebuild the database with the new checkpoint (step 1) and re-run the evaluation (step 2).
3. Point `checkpoint`, `database`, `prediction_settings` in the config at the new files.

The server refuses to start if the database was built with a different checkpoint
(SHA-256 check), so stale embeddings can't be served by accident.

Config keys can also be overridden with env vars: `RETRIEVAL_CHECKPOINT`,
`RETRIEVAL_DATABASE`, `RETRIEVAL_CACHE_ROOT`, `RETRIEVAL_DEVICE`, `RETRIEVAL_CORS_ORIGINS`
(comma separated; default `*`).

---

## API

Base URL: `http://<host>:8000`. All bodies are JSON. Errors: `422` with `{"detail": ...}`
for an unusable drawing (fewer than 2 points, empty, wrong layout), `404` for an unknown
sketch id, `503` if the model is not loaded.

### Sending a drawing

`/query`, `/predict` and `/retrieve` take the same drawing fields (`/classify` has its own schema, above):

| field | type | default | meaning |
|---|---|---|---|
| `strokes` | list | required | the drawing, layout given by `format` |
| `format` | `"points"` \| `"quickdraw"` \| `"stroke3"` | `"points"` | see below |
| `exclude_ids` | list of str | `[]` | database ids to leave out of results / kNN |
| `normalized` | bool | `true` | `stroke3` only: already in model space |

* **`points`** (recommended for the canvas): one list per stroke (pen down ... pen up), each a
  list of `[x, y]` canvas coordinates in pixels, y pointing down, in drawing order:
  `[[[x, y], [x, y], ...], [[x, y], ...]]`. Any canvas size and offset works (the
  drawing is resized and translated); send raw pointer positions, no smoothing needed.
* **`quickdraw`**: the QuickDraw ndjson layout, one `[[x0, x1, ...], [y0, y1, ...]]` per stroke.
* **`stroke3`**: `[[dx, dy, pen_up], ...]` already preprocessed (e.g. a `stroke3` echoed
  back). Mostly for testing.

Timing (`t`) is not used, so it can be omitted.

### `POST /classify`  (Anson's `frontend/app.py` protocol)

Request (what `frontend/backend.py: build_request()` sends):

```json
{"format": "stroke3", "points": [[dx, dy, pen_up], ...], "length": 37, "top_k": 5}
```

`points` must already be normalised (his `preprocess()` does this); `length` is optional but,
when given, must equal `len(points)`; `top_k` (1-50) is used for both labels and neighbours;
optional `include_neighbors` (default `true`).

Response:

```json
{
  "predictions": [{"label": "cat", "score": 0.83}, ...],
  "neighbors": [{"id": "cat/full/train/12", "label": "cat", "score": 0.91,
                 "points": [[dx, dy, pen_up], ...]}, ...],
  "method": "fused",
  "classifier": [{"label": "cat", "class_index": 67, "score": 0.8}, ...],
  "knn": [{"label": "cat", "class_index": 67, "score": 0.9}, ...],
  "latency_ms": 30.1
}
```

`predictions` is the served (fused) ranking; `neighbors[i].score` is cosine similarity;
`neighbors[i].points` is the training sketch in the same normalised stroke-3 format as the
request. `classifier`/`knn` are extra and can be ignored.

### `POST /query`  (for a web/canvas frontend that sends raw pixel strokes)

Prediction and similar sketches from a single encoder pass.

Extra fields: `k` (1-100, default 5) neighbours, `top_n` (1-50, default 5) labels per
predictor, `include_strokes` (default `true`).

```json
POST /query
{"strokes": [[[102, 40], [98, 120], [150, 180]], [[60, 60], [200, 60]]], "k": 5}
```

Response:

```json
{
  "prediction": {
    "label": "tree",
    "method": "fused",
    "classifier": [{"label": "tree", "class_index": 312, "score": 0.81}, ...],
    "knn":        [{"label": "tree", "class_index": 312, "score": 0.9}, ...],
    "fused":      [{"label": "tree", "class_index": 312, "score": 0.85}, ...]
  },
  "results": [
    {"rank": 1, "id": "tree/full/train/48213", "db_index": 1561021,
     "label": "tree", "class_index": 312, "similarity": 0.9731,
     "strokes": [[[0.41, 0.0], [0.39, 0.52], ...], [[...]]]},
    ...
  ],
  "input": {"format": "points", "input_points": 57, "input_strokes": 2,
            "sequence_length": 21, "rdp_epsilon": 2.0, "resize_factor": 2.1},
  "latency_ms": 31.4
}
```

(Values above illustrate the shape only.)

* `prediction.label` is the headline answer, taken from `prediction.method`
  (`fused` unless the evaluation found fusion doesn't help on tuning data).
* `score`: probability (classifier), vote share (knn), or their mix (fused); each list sums to <= 1.
* `results[i].similarity`: cosine similarity in [-1, 1], sorted descending.
* `results[i].strokes`: polylines normalised to the unit box (top-left 0,0; longest side 1;
  y down). Multiply by your thumbnail size to draw. Note the first stored point of a
  Sketch-RNN sketch is dropped by the dataset format, so the very first segment can be missing.
* `latency_ms`: server-side processing time for the request.

### `POST /retrieve`

Only the neighbours. Fields: drawing + `k`, `include_strokes`. Response: `{"results": [...], "input": {...}, "latency_ms": ...}`.

### `POST /predict`

Only the labels. Fields: drawing + `top_n`. Response: `{"prediction": {...}, "input": {...}, "latency_ms": ...}`.

### `GET /sketch/{id}`

Strokes of one database sketch, e.g. `GET /sketch/tree/full/train/48213` (URL-encode spaces:
`/sketch/The%20Eiffel%20Tower/full/train/12`). Response: `{"id", "label", "strokes"}`.

### `GET /categories`, `GET /health`, `GET /info`

345 category names in class-index order; liveness + database size; model / database /
prediction settings.

### Minimal frontend call

```js
// strokes: [[[x, y], ...], ...] collected from pointerdown/pointermove/pointerup
async function querySketch(strokes) {
  const r = await fetch("http://127.0.0.1:8000/query", {
    method: "POST",
    headers: {"Content-Type": "application/json"},
    body: JSON.stringify({strokes, k: 5}),
  });
  if (!r.ok) throw new Error((await r.json()).detail);
  return r.json();   // {prediction: {label, ...}, results: [{label, similarity, strokes}, ...]}
}

function drawThumb(ctx, strokes, size) {     // strokes from results[i].strokes (unit box)
  ctx.beginPath();
  for (const line of strokes) line.forEach(([x, y], i) =>
    i ? ctx.lineTo(x * size, y * size) : ctx.moveTo(x * size, y * size));
  ctx.stroke();
}
```

CORS is open (`*`) by default so a dev server on another port can call it; restrict it with
`cors_origins` in the config for anything public.

---

## Evaluation

All numbers below were measured on Mae's M1 Pro (16 GB) on 2026-11-26 with the provisional
6L/4H/d128 checkpoint (`best.pt`, SHA-256 `519c8be8...`). Raw outputs:
[`docs/experiments/retrieval_L6_H4_D128/`](experiments/retrieval_L6_H4_D128/).

**Protocol (keep in mind when quoting these).**

* Queries: the **validation** split (172,500 sketches, 500 per class). Database: the **train**
  split (1,725,000). Query and database IDs are disjoint (checked), so no query retrieves itself.
* **Test was not used.** The verified 345-class cache built on Kaggle contains only train and
  valid, and the test split stays untouched until the final model is chosen. `evaluate_retrieval.py`
  refuses `--split test` without `--allow-test`.
* kNN `k`, vote temperature and fusion weight were chosen on validation **half A** (random half of
  each class, seed 0) and are reported on the other **half B** (86,250 sketches).
* The checkpoint epoch was itself picked by validation accuracy (it is the last epoch, 10/10),
  so these are validation numbers, not held-out test estimates.
* Sanity check: the classifier gets **78.52%** top-1 on the full validation split here (fp32, CPU),
  versus 78.51% reported by the Kaggle run (bf16, T4). The reused model code and weights reproduce.

### Retrieval (half B, 86,250 queries vs 1.725M train sketches)

A retrieved sketch counts as relevant if it has the query's label.

| P@1 | P@5 | P@10 | P@20 | P@50 | P@100 | hit@5 | hit@10 | mAP@100 |
|---|---|---|---|---|---|---|---|---|
| 72.12 | 70.32 | 69.15 | 67.80 | 65.60 | 63.61 | 88.39 | 91.76 | 67.95 |

(hit@K = at least one of the top K has the right label.) So on average 3.5 of the 5 sketches
the frontend shows are of the same category as the drawing.

### Classification (half B)

| predictor | top-1 | top-5 | settings (chosen on half A) |
|---|---|---|---|
| classifier head | 78.58 | 95.00 | – |
| kNN vote | 77.49 | 92.95 | k = 20, softmax(sim / 0.05) weights |
| **fused** (served default) | **79.21** | **95.02** | 0.7 x classifier + 0.3 x kNN(k = 10, T = 0.02) |

kNN alone is about 1.1 points below the classifier; fusing them adds +0.63 points top-1 over
the classifier on half B (+0.64 on half A, where it was chosen). This is one seed and one
checkpoint, so treat the gain as small but consistent across the two halves rather than
established. Full grid: `grid.json`.

kNN top-1 on half B by k (temperature 0.05): k=1 72.12, k=5 76.29, k=10 77.18, k=20 77.49,
k=50 77.10, k=100 76.62.

### Live-drawing preprocessing check

Training sketches were simplified from the original QuickDraw pixels; live drawings go through
our own resize + RDP step instead. To see how much that step alone changes predictions, 6,900
half-B sketches (20 per class) were rendered to 400-px polylines and sent through the canvas
path: classifier top-1 **78.00%** vs 78.88% on the same sketches' cached inputs (94% identical
predictions; median length 41 vs 47 points). Real users will differ from QuickDraw drawers
more than this, so expect lower accuracy on live input; this only bounds the preprocessing effect.

### Latency (single query, M1 Pro, model on CPU)

| measured | p50 | p95 |
|---|---|---|
| HTTP `/query` round trip (client side, k=5 with strokes, 300 sequential requests via uvicorn) | 32.6 ms | 36.9 ms |
| of which server processing (`latency_ms`) | 29.8 ms | 33.6 ms |

In-process breakdown (500 queries, separate `predict` + `retrieve` calls, so two searches):
preprocess 0.7 ms, encoder 4.7 ms, one exact search over 1.725M embeddings ~14 ms with the
database on the Apple GPU (MPS) or ~25 ms on CPU. `/query` does one search for both outputs.
For lower latency: a `--per-class 1000` database (5x smaller), or an approximate index (FAISS) later.

---

## Verification against the real model and data

Run 2026-11-28 on Mae's M1 Pro with `scripts/verify_real_backend.py`, everything over HTTP
against a live uvicorn server serving the real 6L/4H/d128 checkpoint and the full 1,725,000-sketch
train database. Output: [`real_backend_verification.json`](experiments/retrieval_L6_H4_D128/real_backend_verification.json).
All checks passed.

* **Served model**: checkpoint SHA-256 `519c8be8...` (6 layers, 4 heads, d_model 128, FFN 384),
  database built from that same checkpoint, 1,725,000 train sketches.
* **Database build is reproducible**: rebuilding the database from scratch gave byte-identical
  `embeddings.npy`, `labels.npy` and ids.
* **Sketch-to-sketch, exactness** (100 random train sketches sent back as stroke-3): every one
  retrieved itself at rank 1 with cosine 1.0, and `exclude_ids` removed it in 100/100 cases.
* **Sketch-to-sketch and sketch-to-label on unseen sketches** (1,035 validation sketches, 3 per
  class, drawn as 600-px canvas polylines and sent to `/query`):

  | | value |
  |---|---|
  | Precision@5 of returned neighbours | 69.76% |
  | top-1, served (fused) label | 77.00% |
  | top-1, classifier head | 77.00% |
  | top-1, kNN vote | 74.59% |

  This 1,035-sketch sample is small (about +-1.3 points standard error); the 86,250-query
  numbers in [Evaluation](#evaluation) are the ones to quote.
* **Anson's frontend path** (his `frontend/preprocess.py` from `origin/retrieval-frontend`,
  box 255 + RDP 2 + rounding, posted to `/classify` with his request schema), same 1,035
  sketches: top-1 77.00%, Precision@5 68.62%, same label as the `/query` pixel path for 94.0%
  of sketches; median 37 points per sketch (his) vs 41 (server-side) vs 47 (cached originals).
* **Latency** (client-measured HTTP round trip, sequential, CPU):

  | endpoint | p50 | p95 |
  |---|---|---|
  | `/query` (k=5, strokes included) | 34.5 ms | 38.0 ms |
  | `/classify` (top_k=5, neighbour points included) | 33.0 ms | 36.6 ms |
  | `/predict` | 32.4 ms | 35.9 ms |

* **Bundle**: the packed 2.05 GB bundle verified against its manifest, and a server started
  from `configs/retrieval_backend.bundle.json` passed the same checks with the same numbers.

The test split was not read by any of this.
