# Held-out test: validation-selected Geometry5 Transformer

The reduced 15-epoch study selected **Geometry5, 6 Transformer layers, width128,
4 heads, FF384** by validation accuracy before opening the test archives.
The selected checkpoint is epoch15, with 1,037,913 parameters.

- Test top-1: **81.37%** (140,370 / 172,500 correct).
- Test top-5: **95.95%** (165,517 / 172,500).
- Test cross-entropy: 0.691749.
- Validation top-1: 81.34%; test-minus-validation:
  +0.032 percentage points.

## Data and evaluation

All 345 QuickDraw categories, 500 test sketches per class from the official
`.full.npz` **test** split. Sample eligible lengths1..250 using seed42 independently
for test, iterating the same category order as training. All345 full archive MD5s
were verified against the official downloader manifest. Preserve source row IDs.
This is the agreed 500-per-class test subset, not every test drawing Google hosts.

Use the exact training preprocessing functions: aspect-preserving per-sketch
bounding-box scaling, then divide by the unchanged training-fitted standard
deviation (0.12035210854952105). Add centered XY as during training. No test
statistics are fitted. No augmentation, gradient updates or model selection use
test. The model is in eval mode, batch128, with the same CUDA BF16 autocast as
validation. The selected validation score was reproduced before test inference.

Only this preselected model was evaluated. The other three configurations have
validation results only; do not rank models using these test scores. One seed and
this result do not prove statistical significance, convergence or retrieval quality.
Historical teammate sample equivalence remains uncertified.

## Evidence

- `selection_before_test.json`: frozen validation selection and weight hash.
- `metrics_test.json`: exact held-out aggregate metrics.
- `test_data_manifest.json`: sampling, normalization, archive and cache hashes.
- `per_class.csv` / `per_class.json`: per-category test accuracy.
- `confusion_counts.csv`: rows are actual classes, columns predicted classes.
- `audit.json`: independent recount from all saved predictions and checksum audit.

Raw datasets, model weights and per-example prediction arrays remain local.
Reproduce with `python -m experiments.geometry_test_evaluation` in the documented
local runtime; an existing saved evaluation is retained rather than overwritten.

## 给组员的解释

我先按验证集选择了6层Geometry5 Transformer，再固定它第15轮的最佳权重测官方
test split。345类、每类500张，共172,500张；test top-1为81.37%，
top-5为95.95%。整个过程不重新训练，不用test选择模型或调整参数。
验证准确率为81.34%，两者接近，但不能单凭这一点证明没有偏差。
