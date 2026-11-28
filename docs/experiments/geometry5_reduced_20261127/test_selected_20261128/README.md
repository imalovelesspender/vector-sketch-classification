# Best model: 6-layer Geometry5 Transformer

**Recommended model from this study: the 6-layer Geometry5 Transformer.**
It achieved the highest validation accuracy among the four configurations tested:
**81.34%**. Its held-out test accuracy is **81.37%**, with **95.95% top-5 accuracy**.

The model uses **6 Transformer layers, width 128, 4 attention heads and a
feed-forward width of 384**, with 1,037,913 trainable parameters. Geometry5
represents each pen point using five values: dx, dy, pen state, centered x and
centered y. The selected weights are from epoch 15.

## Why this model

- Adding centered position features improved validation accuracy from 77.50%
  to 79.77% at the same total parameter count.
- Increasing depth from 4 to 6 layers improved it further to **81.34%**, with
  more parameters.
- Increasing attention heads from 4 to 8 reached 79.96%, only 0.19 percentage
  points above the four-layer Geometry5 baseline.

The six-layer model is therefore the recommended candidate for integration
from these experiments. This recommendation is based on classification results;
retrieval performance and compatibility with the demo still need evaluation.
See the [full comparison](../RESULTS.md).

## Test results

- **Top-1: 81.37%** — the highest-scoring label was correct for 140,370 of
  172,500 sketches.
- **Top-5: 95.95%** — the correct label appeared among the five highest-scoring
  labels for 165,517 sketches.
- Cross-entropy loss: 0.691749.
- Validation top-1: 81.34%; test accuracy was 0.032 percentage points higher.

The model was selected using validation accuracy before the test data was opened.
Only this selected model was evaluated on the test set.

## Data and evaluation

All 345 QuickDraw categories, 500 test sketches per class from the official
`.full.npz` **test** split. Sketches with 1–250 points were sampled using seed 42,
independently for test, in the same category order as training. All 345 full archive
MD5s were verified against the official downloader manifest. Source row IDs were preserved.
This is the agreed 500-per-class test subset, not every test drawing Google hosts.

Use the exact training preprocessing functions: aspect-preserving per-sketch
bounding-box scaling, then divide by the unchanged training-fitted standard
deviation (0.12035210854952105). Add centered XY as during training. No test
statistics are fitted. No augmentation, gradient updates or model selection use
test. The model is in evaluation mode, batch size 128, with the same CUDA BF16 autocast as
validation. The selected validation score was reproduced before test inference.

Only this preselected model was evaluated. The other three configurations have
validation results only; do not rank models using these test scores. One seed and
this result do not prove statistical significance, convergence or retrieval quality.
Exact sample equivalence with other project members' historical runs has not been verified.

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
