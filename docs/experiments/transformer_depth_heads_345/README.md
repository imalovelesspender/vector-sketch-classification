# Point-based (stroke-3) Transformer: depth, attention-head and width ablation

345 QuickDraw classes, point-based input (3 features: dx, dy, pen_up), same data and protocol
as the BiLSTM-256 baseline. Validation results only; the test split was not loaded.

## Results (validation, all runs 10/10 epochs, best epoch = 10 for every run)

| Run | Layers | Heads | d_model | FFN | Trainable params | Val top-1 | Val top-5 | Train time |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Baseline** `L4_H4_D128` | 4 | 4 | 128 | 384 | 706,905 | **75.81%** | 93.89% | 4.17 h |
| Depth-small `L2_H4_D128` | 2 | 4 | 128 | 384 | 376,153 | 63.10% | 87.45% | 2.15 h |
| Depth-large `L6_H4_D128` | 6 | 4 | 128 | 384 | 1,037,657 | 78.51% | 94.99% | 6.21 h |
| Heads-small `L4_H2_D128` | 4 | 2 | 128 | 384 | 706,905 | 72.81% | 92.74% | 3.71 h |
| Heads-large `L4_H8_D128` | 4 | 8 | 128 | 384 | 706,905 | 76.15% | 94.10% | 5.37 h |
| *Additional width* `width_extra_L4_H4_D64` | 4 | 4 | 64 | 192 | 189,785 | 62.40% | 87.26% | 3.15 h |
| *Additional width* `width_extra_L4_H4_D192` | 4 | 4 | 192 | 576 | 1,551,705 | 78.56% | 95.01% | 5.71 h |

Train time is the sum of per-epoch training time (excluding validation) on one Tesla T4.
`L4_H8_D128` was interrupted by the session limit after epoch 1 and resumed from `last.pt`
(model, optimizer, step and RNG state) in a second session.

Validation top-1 per epoch:

| Run | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| L4_H4_D128 | 45.06 | 59.66 | 66.18 | 69.87 | 71.87 | 73.30 | 74.63 | 75.25 | 75.67 | 75.81 |
| L2_H4_D128 | 40.35 | 49.01 | 53.90 | 56.88 | 59.23 | 60.44 | 61.74 | 62.58 | 63.00 | 63.10 |
| L6_H4_D128 | 49.16 | 63.55 | 69.87 | 72.86 | 74.80 | 76.12 | 77.35 | 78.01 | 78.43 | 78.51 |
| L4_H2_D128 | 43.03 | 55.16 | 61.52 | 65.68 | 68.43 | 69.49 | 71.38 | 72.26 | 72.68 | 72.81 |
| L4_H8_D128 | 46.03 | 60.31 | 66.18 | 70.17 | 72.11 | 73.71 | 74.93 | 75.58 | 76.08 | 76.15 |
| width_extra_D64 | 35.13 | 44.69 | 50.98 | 54.99 | 57.90 | 59.57 | 61.00 | 61.90 | 62.36 | 62.40 |
| width_extra_D192 | 53.77 | 65.48 | 70.14 | 73.27 | 74.88 | 76.11 | 77.35 | 78.10 | 78.46 | 78.56 |

## Comparison with the BiLSTM-256 baseline

BiLSTM-256 (point-based): 711,513 parameters, 75.19% validation top-1.

- At matched size (~707k vs 711k parameters), the 4-layer Transformer reaches 75.81% (+0.62)
  with 4 heads and 76.15% (+0.96) with 8 heads.
- Depth matters most: 2 → 4 → 6 layers gives 63.10 → 75.81 → 78.51.
- More heads help at a fixed parameter count, with diminishing returns: 2 → 4 → 8 heads gives
  72.81 → 75.81 → 76.15 (8 heads is about 29% slower per epoch than 4 on a T4).
- Width: d_model 64 → 128 → 192 gives 62.40 → 75.81 → 78.56. d192 matches 6 layers
  (78.56 vs 78.51) with about 50% more parameters.
- Every run is still improving at epoch 10, so the 10-epoch protocol does not fully converge
  these models; comparisons are at a fixed training budget.
- The baseline agrees with the earlier local 4L/4H run on a different GPU (75.87% val top-1).

## Data and protocol

- Data was rebuilt from the official Sketch-RNN `*.full.npz` archives (MD5-checked) with the
  `data-preprocessing` branch code (`preprocess.ipynb` v2: per-sketch max-bbox scaling, global
  coordinate std fit on train) and the baseline sampler (`run_processed.py`: seed 42,
  5,000 train / 500 valid per class, sketches longer than 250 points excluded).
- Verified before training (see `runs/*/run_info.json` → `data_audit`):
  training-fit scale 0.12035210854952101 (exact match), full split sizes 43,988,874 / 862,500,
  and SHA-256 of the ordered train and valid sample-ID lists identical to the BiLSTM-256
  baseline (`67e6b8af…`, `97160bec…`).
- Training code: cells 1, 5, 7, 9 and 11 of
  `notebooks/archive/transformer_stroke3_local_completed_10epochs.ipynb`, executed unchanged
  (SHA-256 checked); only layers, heads, d_model (FFN = 3 × d_model) and the output path vary.
- Fixed settings: AdamW lr 3e-4, weight decay 0.01, batch 128, 10 epochs, 5% warmup then cosine
  decay, gradient clipping 1.0, dropout 0.1, seed 42, bfloat16 autocast, `best.pt` selected by
  validation top-1, checkpoints and metrics saved every epoch.
- Hardware: Kaggle, 2 × Tesla T4, one run per GPU. PyTorch 2.11.0.

## Files

- `runs/<run>/history.json`: per-epoch train/valid loss, top-1, top-5, seconds, peak GPU memory.
- `runs/<run>/run_info.json`: configuration, parameter count, precision, GPU, data audit, status.
- `runs/<run>/provenance.json`, `runs/<run>/train.log`; `smoke_info.json`: GPU smoke test.
- Code: `kaggle/make_notebook.py` builds `kaggle/transformer_ablation_kaggle.ipynb`.
  Checkpoints (`best.pt`, `last.pt`) are in the Kaggle notebook outputs, not in git.
