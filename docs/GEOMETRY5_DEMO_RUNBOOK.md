# Geometry5 fallback demo: run, verify, and switch models

This is the local, end-to-end demo that uses **Anson's Geometry5 Transformer** (6 layers, 4 heads, width 128, FFN 384, epoch 15)
with Anson's backend code (`anson/geometry5-retrieval`) and Anson's web frontend (`anson/sketch-web-demo/web_demo`).
It serves as the fallback demo whatever model the team picks. Nothing in it retrains a model.

> **Demo index, not the final database.** The retrieval index below holds **100 train sketches per class (34,500)**,
> not the full 1,725,000. Classifier predictions are unaffected; retrieval and kNN numbers are lower than with a full index.

## 1. Artifacts (outside git)

| What | Where | Check |
|---|---|---|
| Checkpoint | `~/Desktop/Geometry5-Transformer-6L-D128-H4-FF384.zip` → `785 project/kaggle_outputs/geometry5_L6_H4_D128/best.pt` (symlink `results/retrieval/checkpoints/G5_L6_H4_D128`) | SHA-256 `118ecd13…4c856`, same as Anson's `selection_before_test.json` |
| Train/valid cache (5 columns) | `…/geometry5_L6_H4_D128/cache/experiment_345_seed42_geometry5` (symlink `results/retrieval/cache/experiment_345_seed42_geometry5`) | Built by `scripts/build_geometry5_cache.py` from the Point3 cache; all 8 files match the SHA-256 values in Anson's protocol |
| Demo index | `results/retrieval/demo_db_G5_pc100` (34,500 × 128, 11 s on MPS) | `meta.json` records the checkpoint SHA |
| Test cache | **missing** (only needed for a test-split retrieval number) | Anson's `ids.npy` hash `2aa0f7c8…` is pinned in `src/retrieval/data.py` |

## 2. Run it

```bash
cd "~/Desktop/11785 Intro to dl/785 project/vector-sketch-classification"
# (once) demo index: 100 train sketches per class
python scripts/build_embedding_db.py \
  --checkpoint results/retrieval/checkpoints/G5_L6_H4_D128/best.pt \
  --cache-root results/retrieval/cache/experiment_345_seed42_geometry5 \
  --out results/retrieval/demo_db_G5_pc100 --per-class 100 --device mps
# backend (Anson's example config + paths through environment variables)
RETRIEVAL_CONFIG=configs/retrieval_backend.geometry5.example.json \
RETRIEVAL_CHECKPOINT=results/retrieval/checkpoints/G5_L6_H4_D128/best.pt \
RETRIEVAL_DATABASE=results/retrieval/demo_db_G5_pc100 \
RETRIEVAL_CACHE_ROOT=results/retrieval/cache/experiment_345_seed42_geometry5 \
uvicorn src.api.app:create_app --factory --port 8000
# web frontend, from a checkout of anson/sketch-web-demo (a second terminal)
cd web_demo && python -m http.server 8787
```

Open http://127.0.0.1:8787, choose **Backend settings**, enter `http://127.0.0.1:8000`, draw, then select **Find matches**.
The pygame frontend (`retrieval-frontend`) works against the same server when its `configs/frontend.json` URL is
`http://127.0.0.1:8000/classify` (its default `/predict` expects a different request body).

## 3. What was verified (30 Nov 2026, M1 Pro, MPS)

* Unit tests: `python -m unittest tests.test_retrieval_backend`, 10/10 OK, including two Geometry5 tests
  (3-column live input equals the 5-column cached input; self-retrieval through `/query` and `/classify`).
  `anson/sketch-web-demo`: `python -m tests.smoke_test` and `python -m tests.processed_format_test` pass.
* Web demo in a browser: the bundled cat example returned **Cat 98.1%** with 5 cat neighbours (cosine 0.85–0.89);
  a freehand house drawn on the canvas returned **House 89.1%** (Church 4.8%, Barn 2.9%) and neighbours
  House/House/House/Barn/House (0.70–0.77), about 55 ms server time. No console errors.
  Screenshot: `results/retrieval/demo_G5_pc100_verify/web_demo_house.jpg`.
* HTTP verification (`scripts/verify_real_backend.py`, report in `results/retrieval/demo_G5_pc100_verify/verification.json`),
  1,035 validation sketches (3 per class) redrawn as 600-px canvas strokes, demo index:

| Check | Result |
|---|---|
| Self-retrieval of 100 indexed train sketches | 100/100 at rank 1 (cosine 1.0); `exclude_ids` removes them 100/100 |
| `/query` (web demo format), top-1 classifier / kNN / fused | 80.10 / 71.98 / 78.74 % |
| `/query` Precision@5 (34.5k index) | 63.65 % |
| Pygame preprocessing + `/classify` | top-1 78.74 %, P@5 62.55 %, same label as web path 96.33 % |
| Round-trip latency p50 / p95 | `/query` 13.0 / 15.2 ms; `/classify` 12.1 / 13.5 ms |

These are small-sample validation numbers on a reduced index; they are **not** report numbers. The served
method is `classifier` (Anson's config). kNN is weaker than the classifier here because the index has only 100
sketches per class.

## 4. Switching to another Transformer checkpoint

Configuration-driven (no code change): checkpoint path, database path, cache root, device, CORS origins,
prediction method/k/temperature/alpha, and the architecture name (inferred from the checkpoint, or set with
`"architecture"` in the config). Layer count, heads, width, FFN size and dropout are read from the checkpoint's
`config`, so any depth/width of an **existing family** loads without edits.

Per model family (code): one builder function in `src/retrieval/models.py` (`BUILDERS`) that

1. rebuilds the network from the checkpoint and loads `model_state`;
2. returns the 128-d (or other) embedding taken **before** the classification head;
3. converts the backend's live input (stroke-3 `[N, 3]`, already normalised with `uniform_scale` and divided by
   the coordinate scale) into the model's input representation (e.g. `[dx, dy, pen, centered_x, centered_y]`).

Families today: `stroke3_transformer` (Point3, archived notebook cell 7) and `geometry5_transformer` (Anson).
Things that are fixed inside a family: 250 sinusoidal positions in Anson's `Classifier`, the 5-column input of
Geometry5, and the coordinate scale (`0.12035210854952…`; the builder refuses a checkpoint with a different one).

Steps for a new checkpoint, in order:

1. Load it: `python -c "from src.retrieval.models import load_model; print(load_model('<ckpt>').describe())"`.
   If no builder matches, add one (step 2) — about 30 lines, modelled on `build_geometry5_transformer`.
2. Equivalence test: embeddings from the live 3-column path must equal those from the cached input
   (see `Geometry5BackendTest.test_architecture_and_live_input_equivalence`).
3. Classifier sanity check: full-validation top-1 through the backend must reproduce the training log.
4. Build a demo index (`--per-class 100`, seconds) and run `scripts/verify_real_backend.py`.
5. When the model is final: build the full index (~2–3 min on MPS for 1.725M sketches) and run
   `scripts/evaluate_retrieval.py` (validation halves A/B); a test number only with `--allow-test --settings`.

### Sihui's Transformer (85.99 %)

Her pushed notebook (`transformer-baseline`, "Transformer 5-features.ipynb") uses the archived stroke-3 Transformer
with `nn.Linear(5, dim)` and `add_centered_coordinates`, which is the same feature formula as Anson's `geometry5()`.
So the API, frontends, preprocessing, 5-column cache, database code, search, kNN and evaluation scripts are reusable
as they are. What is needed:

* **her checkpoint and the exact model code of the 85.99 % run** (not pushed yet);
* a builder (likely `stroke3_transformer` with a 5-column input plus the centring step, ~30 lines) and its equivalence test;
* confirmation of the coordinate scale, max length and train subset ("full-scale" may mean more than 5,000 sketches per
  class; the index should use the same train split the model was trained on);
* then steps 3–5 above.

## 5. Exporting Mae's experiment results (report and W&B), no retraining

`scripts/export_report_results.py` reads only committed result files: the Point3 ablation runs on
`origin/mae/transformer-depth-heads` (`docs/experiments/transformer_depth_heads_345/runs/*`) and the Point3 retrieval
evaluation in `docs/experiments/retrieval_L6_H4_D128/`. All numbers are validation numbers; the test split was not used.

```bash
git fetch origin mae/transformer-depth-heads
python scripts/export_report_results.py --out docs/report_results      # CSV + JSON only, nothing uploaded
```

Outputs: `point3_ablation.csv` (one row per run: layers, heads, width, params, best valid top-1/top-5, train hours),
`point3_ablation_history.csv` (per-epoch curves), `retrieval_point3.csv` (P@K, hit@K, mAP@100, classifier/kNN/fused
top-1 on validation halves A, B and full) and `summary.json`.

To upload the same results to the team's W&B project (7 ablation runs with per-epoch curves, group
`point3_transformer_ablation`, plus one `retrieval_eval` run):

```bash
pip install wandb && wandb login          # your own API key; never commit it
python scripts/export_report_results.py --out docs/report_results \
    --wandb-project vector-sketch-classification --wandb-entity <team-entity>
```

Each run records the git ref/SHA it was exported from and states that nothing was retrained. A
`point3_report_summary` run holds both tables and a versioned artifact `point3_report_results` with the CSVs and the
original retrieval JSON files. Run URLs are written to `docs/report_results/wandb_runs.json`.
Uploaded on 30 Nov 2026 to `yilincu2-carnegie-mellon-university/vector-sketch-classification` (9 runs).

Use the project name and entity the team agreed on (Sihui's notebook logs to project `vector-sketch-classification`).
Running it twice creates duplicate runs; delete the older ones in the W&B UI if that happens.
