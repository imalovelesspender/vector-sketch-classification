# Geometry5 reduced full-data follow-up

User-approved simpler queue: retain Point3 control, Geometry5 base, depth6 and heads8. Defer width256 and both deeper LSTMs. All four retained configurations use 15 epochs, the same 345-class rebuilt data (1,725,000 train / 172,500 validation), seed42, AdamW 0.0003 with 5% warmup + cosine decay, batch128 and BF16 autocast. The four-model table contains validation results only; the separately selected model's held-out test result is reported below.

| Configuration | Best validation top-1 | Best epoch | Parameters |
|---|---:|---:|---:|
| transformer_point3_zero_xy_control | 77.50% | 15 | 707,161 |
| transformer_geometry5_base | 79.77% | 15 | 707,161 |
| transformer_geometry5_depth6 | 81.34% | 15 | 1,037,913 |
| transformer_geometry5_heads8 | 79.96% | 15 | 707,161 |

## 给组员的结论

- 加入中心化位置特征后，准确率由 77.50% 变为 79.77%，变化 +2.27 个百分点。
- 深度从4层增加到6层：变化 +1.57 个百分点，同时参数量增加。
- heads从4变8：变化 +0.19 个百分点，总参数量相同。
- Point3对照将XY两列置零，保持模型总参数量一致；并非历史的三输入投影模型。
- 这是单个seed、固定15轮预算下的验证结果。组员历史实验样本一致性尚未确认，不直接横向排名。
- 本轮没有补跑宽度或深层LSTM，不对这几项作完整训练后的结论。


## Held-out test of the validation-selected model

Geometry5 depth6 was selected by validation before test access. Test top-1 **81.37%**, top-5 **95.95%**, 172,500 official test sketches (500 per class). Only this preselected model was tested. [Protocol, per-class metrics and audit](test_selected_20261128/README.md).
