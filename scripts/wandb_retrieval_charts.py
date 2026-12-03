#!/usr/bin/env python
"""Make the Point3 vs final-Transformer retrieval results visible as W&B charts.

    python scripts/wandb_retrieval_charts.py --entity yilincu2-carnegie-mellon-university \
        --project vector-sketch-classification --point3-run nwlkplgn --final-run 4cmpqtyn

Uses only the committed evaluation files (docs/experiments/retrieval_*/metrics.json); nothing is re-evaluated.
1. Resumes both retrieval runs and logs their curves to HISTORY (x-axis "K", 1..100): P@K and hit@K on
   validation half B, so the default line-chart panels have data and the two runs overlay in the project workspace.
2. Creates one run "retrieval_point3_vs_final" with bar charts (wandb.plot.bar) for every headline metric:
   retrieval (P@1, P@5, hit@5, mAP@100), label accuracy (classifier / kNN / fused top-1), latency (p50 / p95),
   a P@K line chart for both encoders, and the comparison table.
"""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODELS = {"Point3 6L/d128": ROOT / "docs/experiments/retrieval_L6_H4_D128/metrics.json",
          "Final 8L/d256": ROOT / "docs/experiments/retrieval_final_L8_D256/metrics.json"}
KS = [1, 5, 10, 20, 50, 100]


def curves(m):
    r = m["half_B_reported"]["retrieval"]
    return [(k, r[f"P@{k}"], r.get(f"hit@{k}")) for k in KS]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--entity", required=True)
    ap.add_argument("--project", required=True)
    ap.add_argument("--point3-run", required=True)
    ap.add_argument("--final-run", required=True)
    a = ap.parse_args()
    import wandb

    ms = {k: json.loads(p.read_text()) for k, p in MODELS.items()}
    common = dict(entity=a.entity, project=a.project)

    # 1. history curves in the existing runs
    for (name, m), rid in zip(ms.items(), (a.point3_run, a.final_run)):
        run = wandb.init(**common, id=rid, resume="must")
        run.define_metric("K")
        run.define_metric("halfB_curve/*", step_metric="K")
        for k, p, h in curves(m):
            row = {"K": k, "halfB_curve/precision_at_K": p}
            if h is not None:
                row["halfB_curve/hit_at_K"] = h
            run.log(row)
        run.finish()

    # 2. comparison run with bar charts
    run = wandb.init(**common, name="retrieval_point3_vs_final", job_type="comparison", group="retrieval",
                     tags=["retrieval", "comparison", "final", "point3"],
                     notes="Validation half B (86,250 queries), index = 1,725,000 train sketches; kNN/fusion tuned on "
                           "half A. Values copied from committed metrics.json files; nothing re-evaluated. "
                           "Final-model latency measured while another training job shared the GPU (upper bound).",
                     config={"source_point3": "docs/experiments/retrieval_L6_H4_D128/metrics.json",
                             "source_final": "docs/experiments/retrieval_final_L8_D256/metrics.json",
                             "point3_run": a.point3_run, "final_run": a.final_run})
    metrics = {
        "retrieval": [("P@1", lambda m: m["half_B_reported"]["retrieval"]["P@1"]),
                      ("P@5", lambda m: m["half_B_reported"]["retrieval"]["P@5"]),
                      ("hit@5", lambda m: m["half_B_reported"]["retrieval"]["hit@5"]),
                      ("mAP@100", lambda m: m["half_B_reported"]["retrieval"]["mAP@100"])],
        "classification": [("classifier top-1", lambda m: m["half_B_reported"]["classifier"]["top1"]),
                           ("kNN top-1", lambda m: m["half_B_reported"]["knn"]["top1"]),
                           ("fused top-1", lambda m: m["half_B_reported"]["fused"]["top1"])],
        "latency_ms": [("total p50", lambda m: m["latency_single_query"]["total_ms"]["p50"]),
                       ("total p95", lambda m: m["latency_single_query"]["total_ms"]["p95"]),
                       ("embed p50", lambda m: m["latency_single_query"]["embed_ms"]["p50"]),
                       ("top-5 search p50", lambda m: m["latency_single_query"]["retrieve_top5_ms"]["p50"])],
    }
    logs, long_rows = {}, []
    for group, items in metrics.items():
        for label, get in items:
            data = [[model, float(get(m))] for model, m in ms.items()]
            long_rows += [[group, label, model, v] for model, v in data]
            t = wandb.Table(data=data, columns=["model", "value"])
            key = f"{group}/{label.replace(' ', '_').replace('@', '_at_')}"
            logs[key] = wandb.plot.bar(t, "model", "value", title=f"{label} ({'ms' if group == 'latency_ms' else '%'})")
            for model, v in data:
                run.summary[f"{key}/{model}"] = v
    logs["retrieval/precision_at_K_curve"] = wandb.plot.line_series(
        xs=KS, ys=[[p for _, p, _ in curves(m)] for m in ms.values()], keys=list(ms),
        title="Precision@K on validation half B", xname="K")
    logs["comparison_table"] = wandb.Table(data=long_rows, columns=["group", "metric", "model", "value"])
    run.log(logs)
    print(run.url)
    run.finish()


if __name__ == "__main__":
    main()
