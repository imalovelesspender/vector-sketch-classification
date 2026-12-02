# Final model in the retrieval application (Sihui's full-scale Transformer)

Measured 2 Dec 2026 on Mae's M1 Pro (16 GB). Evidence files: `docs/experiments/retrieval_final_L8_D256/`.
Point3 reference: `docs/experiments/retrieval_L6_H4_D128/`. Geometry5 stays available as the fallback
(`scripts/start_demo.sh geometry5`, `docs/GEOMETRY5_DEMO_RUNBOOK.md`).

## 1. Checkpoint and compatibility

| Item | Value | How it was checked |
|---|---|---|
| File | `~/Desktop/epoch 11.pt` (52 MB), SHA-256 `7358532f…382680` | received from Sihui (Google Drive) |
| Architecture | pre-norm Transformer, 8 layers, width 256, 4 heads, FFN 512 (2 linear layers), dropout 0.1, attention dropout 0, CLS token, sinusoidal positions (250), 4.31M parameters | all values read from the checkpoint `config`; nothing assumed |
| Code | `SketchClassifier` / `add_centered_coordinates` from Sihui's `notebooks/Transformer 5-features.ipynb` (`transformer-baseline`, cells 8 and 10, SHA-256 checked, unchanged copy in this branch) | `load_state_dict(strict=True)`; stored positional table equals the notebook's formula (max diff 1.5e-5) |
| Input | `stroke3_centered_xy_v1`: [dx, dy, pen, centered x, centered y], `uniform_scale` then ÷ 0.12035210854952101 | same scale as the Point3/Geometry5 caches; her centring equals Anson's `geometry5()` (unit test) |
| Training data | `train_per_class` 70,000 = all official Sketch-RNN train drawings (24,150,000); "original validation/test fixed" | checkpoint config and history (`train.samples` 24,150,000) |
| Best epoch | 11 (of 15 planned), validation top-1 86.81 % (stored `best_acc`) | checkpoint history |
| Reproduced | validation top-1 **86.80 %** on our 172,500-sketch validation cache (fp32, MPS) | `metrics.json`, `full_split.classifier` |
| 86.93 % | **not found** in the checkpoint, on any GitHub branch or PR, or in W&B projects visible to Mae (run `spl1d5b3` not reachable) | to be confirmed by Sihui; do not cite until confirmed |

Classes: the checkpoint stores no class list. The index uses the cache's category order (the order of
`manifest['class_to_index']` in Sihui's notebook); the reproduced 86.80 % confirms that the order matches.

## 2. Leakage check

* Queries are the 172,500 **validation** sketches (500 per class, `<class>/full/valid/<i>`); the index is the same
  1,725,000 **train** sketches (5,000 per class, `<class>/full/train/<i>`) used for Point3. ID overlap: 0.
* The model was trained on the official train split only (config above), so validation queries were not seen in training.
  The index drawings were in its training set, as they were for Point3; this is the intended retrieval setting.
* Exact-content check (stroke bytes): 1 of 172,500 validation drawings (`violin/full/valid/1895`) is byte-identical to
  an index drawing (`violin/full/train/149071`), a duplicate inside QuickDraw itself; it affects Point3 and the final
  model identically. `leakage_valid_vs_train_db.json`.
* Test split: not used.

## 3. Protocol (unchanged from Point3)

`scripts/evaluate_retrieval.py`, identical settings: exact cosine search over L2-normalised embeddings, every
validation sketch is a query, the index holds only train sketches. kNN (k, temperature) and fusion (k, T, α) are
chosen on validation half A (per-class random half, seed 0) and reported on half B. Model on CPU for latency,
search on MPS, 520 single queries (first 20 warm-up). The checkpoint was selected on validation accuracy by its trainer,
so these are validation numbers, not a held-out test estimate.

## 4. Comparison with Point3 (validation half B, 86,250 queries, index = 1,725,000 train sketches)

| Metric | Point3 6L/4H/d128 | Final 8L/4H/d256 | Δ |
|---|---|---|---|
| Embedding size | 128 | 256 | |
| P@1 | 72.12 | **80.77** | +8.65 |
| P@5 | 70.32 | **80.00** | +9.68 |
| P@10 | 69.15 | 79.43 | +10.28 |
| hit@5 | 88.39 | **92.45** | +4.06 |
| hit@10 | 91.76 | 94.63 | +2.87 |
| mAP@100 | 67.95 | **79.04** | +11.09 |
| Classifier top-1 / top-5 | 78.58 / 95.00 | **86.78 / 97.73** | +8.20 |
| kNN top-1 (k=20, T=0.05 for both) | 77.49 | 84.69 | +7.20 |
| Fused top-1 | 79.21 (k=10, T=0.02, α=0.3) | 86.79 (k=5, T=0.05, α=0.1) | +7.58 |
| Canvas path: top-1 / agreement with cached input (6,900 sketches) | 78.00 / 93.97 % | 85.70 / 96.48 % | |
| Single query, end to end p50 / p95 (ms) | 34.8 / 45.0 | 43.7 / 125.6 * | |
| of which embedding p50 (ms) | 4.7 | 12.6 * | |
| HTTP `/query` round trip p50 (ms), 1,035 validation drawings | 32.6–34.5 | 31.5 * | |

\* Final-model latency was measured while Mae's HW4 training ran on the same GPU (Point3 was measured on an idle
machine), so the final p95 and the embedding time are upper bounds. Full-split and half-A numbers are within 0.15
points of half B (`metrics.json`).

Fusion: with the stronger classifier, the fused score adds only +0.01 points on half B (α = 0.1 chosen on half A);
the demo shows the classifier prediction.

## 5. Draft for the final report

### 5.4 Sketch retrieval and live demo (draft)

We reuse the classifier's encoder as a sketch embedding: the 256-dimensional LayerNorm(CLS) vector taken before the
classification head, L2-normalised. All 1,725,000 training sketches of our 345-class subset (5,000 per class) are
embedded once (38 min on an Apple M1 Pro GPU) and searched exactly by cosine similarity. A query returns the five most
similar training sketches and a label; the label can come from the classifier, from a similarity-weighted vote of the
k nearest neighbours, or from a fusion of the two, with k, temperature and fusion weight chosen on one half of the
validation set and reported on the other half (86,250 queries). Validation sketches never appear in the index or in
the model's training data.

With the final Transformer, 80.0 % of the five retrieved sketches share the query's class (P@5), at least one of the five
does for 92.5 % of queries (hit@5), and mAP@100 is 79.0 %. Compared with the 6-layer, 128-wide Point3 Transformer from
our ablation, retrieval improves by 9.7 points P@5 and 11.1 points mAP@100, slightly more than classification accuracy
(+8.2 points, 78.6 → 86.8 %). kNN voting reaches 84.7 %, below the classifier; fusing the two gives no meaningful gain
(86.8 %), so the demo reports the classifier's prediction together with the retrieved neighbours. A FastAPI backend
serves the model; the browser demo sends raw canvas strokes, which the backend simplifies and normalises exactly as in
training (median round trip 31.5 ms on a laptop). Drawings made on the canvas are classified with 85.7 % accuracy versus 87.1 %
for the same validation sketches taken from the preprocessed cache, a 96.5 % agreement.

### Table 5 (draft)

Table 5: Sketch-to-sketch retrieval and label prediction on the validation set (half B, 86,250 queries; index of
1,725,000 training sketches; exact cosine search). Point3 is the 6-layer, 128-wide stroke-3 Transformer from our
ablation; Final is the 8-layer, 256-wide full-scale Transformer with centred coordinates.

| Model | P@1 | P@5 | hit@5 | mAP@100 | Classifier | kNN | Fused | Latency p50 (ms) |
|---|---|---|---|---|---|---|---|---|
| Point3 (6L, d128) | 72.1 | 70.3 | 88.4 | 68.0 | 78.6 | 77.5 | 79.2 | 34.8 |
| Final (8L, d256) | **80.8** | **80.0** | **92.5** | **79.0** | **86.8** | **84.7** | **86.8** | 43.7† |

† measured with another training job on the same GPU.

## 6. Demo for the recording (slide 14)

```bash
cd ~/"Desktop/11785 Intro to dl/785 project/vector-sketch-classification"
scripts/start_demo.sh final        # full 1,725,000-sketch index; prints "Open: …" when ready (~30 s)
```

Open http://127.0.0.1:8787/?api=http://127.0.0.1:8000 (connects to the backend automatically; the header shows
"API mode"). Ctrl-C stops both servers. Other modes: `final-demo` (100 per class index), `geometry5` (fallback).
For a clean recording: close other tabs, zoom the browser so the drawing board and the five neighbours fit on one screen,
draw one or two clear objects (e.g. a house, a cat face), and select **Find matches**. Stop the HW4 run first if
possible, since it shares the GPU and slows the first query.

End-to-end check on the full index (`real_backend_verification.json`): 1,035 validation drawings sent as canvas strokes
to `/query`: classifier top-1 85.89 %, P@5 78.80 %; Anson's pygame preprocessing through `/classify`: top-1 84.25 %,
same label as the web path for 96.33 %; 100/100 indexed sketches retrieve themselves at rank 1; no failures.
