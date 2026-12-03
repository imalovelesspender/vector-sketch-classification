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

### Label prediction: tuning on half A only, decision

The 330-setting grid (k ∈ {1, 5, 10, 20, 50, 100} × temperature ∈ {none, 0.01, 0.02, 0.05, 0.1} × α ∈ {0, 0.1, …, 1})
was rerun for the new encoder; every choice below uses `acc_A` only (`grid.json`, `prediction_settings.json`:
`"chosen_on": "valid half A"`, checkpoint SHA recorded). Half B was not used for any choice.

| Label method | chosen on half A | half A top-1 | **half B top-1** |
|---|---|---|---|
| Classifier (α = 0) | — | 86.82 | **86.78** |
| kNN vote (α = 1) | k = 20, T = 0.05 | 84.65 | 84.69 |
| Fused, tuned | k = 5, T = 0.05, α = 0.1 | 86.91 | 86.79 |
| Fused, untuned server default (k = 10, T = 0.05, α = 0.5) | not tuned | 86.46 | 86.37 |

The earlier impression that fusion lowers accuracy came from the untuned server default (last row; also the 84.44 %
in the first 1,035-drawing HTTP check). Tuned fusion is +0.01 points on half B (12 more correct out of 86,250), which is
not a meaningful improvement. **The demo therefore predicts labels with the classifier alone** and keeps cosine kNN
retrieval for the five neighbours; the kNN and fused scores are still returned by the API and reported here.
Config: `configs/retrieval_backend.final.example.json` (tuned settings file, `default_method: classifier`).

## 5. Final text for the report

### 5.4 Sketch retrieval and live demo

We reuse the final classifier's encoder as a sketch embedding: the 256-dimensional LayerNorm(CLS) vector taken before
the classification head, L2-normalised. All 1,725,000 training sketches of our 345-class subset (5,000 per class) are
embedded once (38 min on an Apple M1 Pro GPU while another job shared it) and searched exactly by cosine similarity. A
query returns the five most similar training sketches and a label. We compare three ways of predicting the label: the
classifier's softmax, a similarity-weighted vote of the k nearest neighbours, and a weighted fusion of the two. Their
hyperparameters (k, vote temperature, fusion weight) are chosen on one half of the validation set (86,250 sketches per
half, split per class) and all numbers are reported on the other half. Validation sketches are not in the index and were
not used to train the model; the index sketches belong to the model's training data, as they would in a deployed system.

Table 5 compares this encoder with the 6-layer, 128-wide Point3 Transformer from our ablation, using the same index
and protocol. With the final model, 80.0 % of the five retrieved sketches share the query's class (P@5), at least one of
the five does for 92.5 % of queries (hit@5), and mAP@100 reaches 79.0 %. Retrieval improves more than classification:
+9.7 points P@5 and +11.1 points mAP@100, against +8.2 points top-1 accuracy (78.6 → 86.8 %). A larger, better-trained
encoder therefore also produces a more class-consistent embedding space, not only a better decision boundary.

For label prediction, kNN voting (84.7 %) stays below the classifier (86.8 %), and the best fusion chosen on the tuning
half adds only 0.01 points on the reported half. With the Point3 encoder fusion gained 0.6 points (78.6 → 79.2 %); the
stronger classifier leaves little that the neighbours can correct. The demo therefore shows the classifier's top-5
categories with their probabilities next to the five retrieved sketches and their cosine similarities.

A FastAPI backend serves the model and the index; Anson's browser demo sends raw canvas strokes, which the backend
resizes, simplifies (RDP) and normalises exactly as in training before embedding. Over HTTP, 1,035 validation sketches
redrawn as canvas strokes were classified with 85.9 % top-1 accuracy, with P@5 of 78.8 %, and a query took 31.5 ms (median)
end to end on a laptop. On 6,900 validation sketches the canvas path reaches 85.7 % against 87.1 % for the cached input
(96.5 % identical predictions); the gap comes from the canvas resampling and simplification.

**Limitations.**
(i) All retrieval numbers are on the validation split. The checkpoint's epoch was selected on the same split by its
trainer, so they are slightly optimistic; the test split was not used for retrieval.
(ii) Relevance is defined by class label only. A neighbour of the same class but a different style counts as correct,
and a visually near-identical sketch of a confusable class (e.g. cat vs tiger) counts as wrong.
(iii) The index holds 5,000 of the 70,000 training sketches per class (the subset used for Point3, for comparability).
Exact search over 1.725M × 256 floats needs 1.8 GB and about 15 ms per query on a laptop GPU; a larger index would need
approximate search.
(iv) QuickDraw contains duplicate drawings: one validation sketch is byte-identical to an index sketch (1 of 172,500).
(v) Latency for the final model was measured while another training job used the same GPU, so it is an upper bound;
the first query after start-up takes about 1 s.
(vi) The classifier is sensitive to drawing style that differs from QuickDraw, such as ruler-straight strokes: an
idealised house drawn with perfectly straight lines was labelled "garden hose" (57 %) although all five retrieved
neighbours were houses.

### Table 5

Table 5: Sketch-to-sketch retrieval and label prediction on validation half B (86,250 queries; index = 1,725,000
training sketches; exact cosine search). kNN and fusion settings were chosen on validation half A. Point3: 6-layer,
128-wide stroke-3 Transformer from our ablation. Final: 8-layer, 256-wide Transformer with centred coordinates,
trained on 70,000 sketches per class.

| Encoder | Dim | P@1 | P@5 | hit@5 | mAP@100 | Classifier | kNN | Fused | Latency p50 / p95 (ms) |
|---|---|---|---|---|---|---|---|---|---|
| Point3 (6L, d128) | 128 | 72.1 | 70.3 | 88.4 | 68.0 | 78.6 | 77.5 | 79.2 | 34.8 / 45.0 |
| Final (8L, d256) | 256 | **80.8** | **80.0** | **92.5** | **79.0** | **86.8** | **84.7** | **86.8** | 43.7 / 125.6† |

Classifier, kNN and Fused are top-1 accuracy (%). kNN: k = 20, T = 0.05 for both encoders. Fused: Point3 k = 10,
T = 0.02, α = 0.3; Final k = 5, T = 0.05, α = 0.1. Latency: one query end to end (preprocessing, embedding, label
prediction, top-5 search), model on CPU, search on an Apple M1 Pro GPU. † measured while another training job shared
the GPU. The demo uses classifier labels.

## 6. Demo for the recording (slide 14)

```bash
cd ~/"Desktop/11785 Intro to dl/785 project/vector-sketch-classification"
scripts/start_demo.sh final        # epoch 11 + full 1,725,000-sketch index; warms up, then prints "Open: …" (~30 s)
```

Open **http://127.0.0.1:8787/?api=http://127.0.0.1:8000** (connects to the backend automatically; the header shows
"API mode", the prediction panel is tagged "Classifier"). Ctrl-C stops both servers. Other modes: `final-demo`
(100-per-class index), `geometry5` (fallback). Check what is served: `curl -s http://127.0.0.1:8000/info` shows
`stroke3_centered_xy_transformer`, checkpoint SHA `7358532f…`, database size 1,725,000.

Recording tips: draw freehand with the mouse or trackpad like a QuickDraw player (quick, slightly wobbly strokes) rather
than perfectly straight lines; the built-in Cat / Fish / House examples are reliable fallbacks. Zoom the browser so the
board, the predictions and the five neighbours fit on one screen.

Verified 3 Dec 2026 on the full index (`real_backend_verification.json` and browser):
* browser, examples: Cat → cat 99.7 % (5 cat neighbours, 0.93–0.94); Fish → fish 99.5 % (4 fish + 1 shark);
  House → house 99.8 % (5 houses); about 100–140 ms server time per query in the page;
* 1,035 validation drawings as canvas strokes to `/query`: classifier top-1 85.89 %, P@5 78.80 %; Anson's pygame
  preprocessing through `/classify`: top-1 84.25 %, same label as the web path 96.33 %; 100/100 indexed sketches retrieve
  themselves at rank 1; no failures. (The kNN/fused numbers in that file used the untuned server default, see §4.)
