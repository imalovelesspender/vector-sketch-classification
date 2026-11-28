# Geometry5 model comparison

**Best model in this study: the 6-layer Geometry5 Transformer, with width 128,
4 attention heads and feed-forward width 384.** It achieved **81.34% validation
accuracy** and **81.37% test accuracy**. This is the recommended candidate from
these experiments for model integration.

## Experimental setup

All four configurations use the same 345-class dataset: 1,725,000 training and
172,500 validation sketches, or 5,000 training and 500 validation examples per
class. Each model was trained for 15 epochs with seed 42, AdamW at learning rate
0.0003, 5% warmup followed by cosine decay, batch size 128 and BF16 autocast.

Point3 uses dx, dy and pen state. Geometry5 adds centered x and y positions.
The Point3 control supplies zeros in the two position columns so that its total
parameter count matches the Geometry5 baseline.

## Validation results

| Configuration | Best validation top-1 | Best epoch | Parameters |
|---|---:|---:|---:|
| transformer_point3_zero_xy_control | 77.50% | 15 | 707,161 |
| transformer_geometry5_base | 79.77% | 15 | 707,161 |
| **transformer_geometry5_depth6 — best** | **81.34%** | 15 | 1,037,913 |
| transformer_geometry5_heads8 | 79.96% | 15 | 707,161 |

## Findings

- **Position features helped:** Geometry5 improved accuracy by 2.27 percentage
  points over the Point3 control at the same total parameter count.
- **Greater depth helped most among the tested architecture changes:** six layers
  improved accuracy by another 1.57 percentage points over the four-layer
  Geometry5 baseline. This also increased parameter count.
- **More attention heads had a small observed effect:** eight heads improved
  accuracy by 0.19 percentage points at the same total parameter count.

These are single-seed results under a fixed 15-epoch budget. The small head-count
difference does not establish statistical significance. The Point3 control is a
five-column projection with zero XY inputs, rather than the historical
three-column projection. Width and deeper LSTM follow-ups were deferred and
are not part of this completed study. Exact sample identity with other project
members' historical runs has not been verified.


## Held-out test of the validation-selected model

Geometry5 depth6 was selected by validation before test access. Test top-1 **81.37%**, top-5 **95.95%**, 172,500 official test sketches (500 per class). Only this preselected model was tested. [Protocol, per-class metrics and audit](test_selected_20261128/README.md).
