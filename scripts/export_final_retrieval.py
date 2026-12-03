#!/usr/bin/env python
"""Write the final-model vs Point3 retrieval comparison table and (optionally) upload it to W&B.

    python scripts/export_final_retrieval.py                       # CSV only -> docs/report_results/
    python scripts/export_final_retrieval.py --wandb-project vector-sketch-classification [--wandb-entity E]

Reads only committed evaluation files (no model is run):
  docs/experiments/retrieval_L6_H4_D128/      Point3 6L/4H/d128 (Kaggle ablation checkpoint)
  docs/experiments/retrieval_final_L8_D256/   Sihui's full-scale 8L/4H/d256 Transformer, epoch 11
Both: validation queries, index = the same 1,725,000 train sketches; kNN/fusion settings chosen on
validation half A, numbers reported on half B. W&B: one run "retrieval_final_L8_D256" (summary metrics,
the full A/B/full-split table, the half-A tuning grid) plus artifact "final_retrieval_results".
"""
import argparse
import csv
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNS = {"Point3 6L/4H/d128": ROOT / "docs/experiments/retrieval_L6_H4_D128",
        "Final 8L/4H/d256 (epoch 11)": ROOT / "docs/experiments/retrieval_final_L8_D256"}
PARTS = {"half_B_reported": "valid half B (reported)", "half_A_tuning": "valid half A (tuning)", "full_split": "valid full"}


def rows_for(model, m):
    out = []
    for key, part in PARTS.items():
        d = m[key]
        out.append({"model": model, "split": part, "queries": d["n"], **d["retrieval"],
                    "classifier_top1": d["classifier"]["top1"], "classifier_top5": d["classifier"]["top5"],
                    "knn_top1": d["knn"]["top1"], "knn_k": d["knn"]["k"], "knn_T": d["knn"]["temperature"],
                    "fused_top1": d["fused"]["top1"], "fused_k": d["fused"]["k"], "fused_T": d["fused"]["temperature"],
                    "fused_alpha": d["fused"]["alpha"],
                    "latency_p50_ms": m["latency_single_query"]["total_ms"]["p50"],
                    "latency_p95_ms": m["latency_single_query"]["total_ms"]["p95"]})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="docs/report_results/retrieval_final_vs_point3.csv")
    ap.add_argument("--wandb-project", default=None)
    ap.add_argument("--wandb-entity", default=None)
    a = ap.parse_args()
    metrics = {k: json.loads((d / "metrics.json").read_text()) for k, d in RUNS.items()}
    rows = [r for k, m in metrics.items() for r in rows_for(k, m)]
    out = ROOT / a.out
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    print(f"wrote {out}")
    if not a.wandb_project:
        return

    import wandb
    final_dir = RUNS["Final 8L/4H/d256 (epoch 11)"]
    m = metrics["Final 8L/4H/d256 (epoch 11)"]
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    cfg = {**m["model"]["config"], "checkpoint_sha256": m["model"]["checkpoint_sha256"], "epoch": m["model"].get("epoch"),
           "database_size": m["database_size"], "database_split": m["database_split"], "queries": m["queries"],
           "export_git_sha": head, "split": "validation (test split not used)", "protocol": m["protocol"],
           "label_prediction_in_demo": "classifier (fusion gain on half B: +0.01 points)",
           "source": "exported from committed evaluation files; no training or evaluation was rerun"}
    run = wandb.init(project=a.wandb_project, entity=a.wandb_entity, name="retrieval_final_L8_D256",
                     job_type="retrieval_eval", group="retrieval", tags=["final", "retrieval"], config=cfg,
                     notes="Sihui's full-scale Transformer (epoch 11) as retrieval encoder; same index and protocol as Point3.")
    for key, tag in (("half_B_reported", "halfB"), ("half_A_tuning", "halfA"), ("full_split", "full")):
        d = m[key]
        run.summary.update({f"{tag}/{k}": v for k, v in d["retrieval"].items()})
        run.summary.update({f"{tag}/{c}_top1": d[c]["top1"] for c in ("classifier", "knn", "fused")})
        run.summary.update({f"{tag}/{c}_top5": d[c]["top5"] for c in ("classifier", "knn", "fused")})
    lat = m["latency_single_query"]
    run.summary.update({f"latency/{k}_p50": v["p50"] for k, v in lat.items() if isinstance(v, dict)})
    run.summary.update({f"latency/{k}_p95": v["p95"] for k, v in lat.items() if isinstance(v, dict)})
    run.summary.update({f"canvas/{k}": v for k, v in m["canvas_path_check"].items() if isinstance(v, (int, float))})
    grid = json.loads((final_dir / "grid.json").read_text())
    cols = ["k", "temperature", "alpha", "acc_A", "acc_B"]
    run.log({"comparison_table": wandb.Table(columns=list(rows[0]), data=[list(r.values()) for r in rows]),
             "tuning_grid_halfA": wandb.Table(columns=cols, data=[[g[c] if g[c] is not None else -1 for c in cols] for g in grid])})
    art = wandb.Artifact("final_retrieval_results", type="results", metadata={"export_git_sha": head},
                         description="Final-model retrieval evaluation (validation only) and Point3 comparison")
    for f in sorted(final_dir.iterdir()):
        art.add_file(str(f), name=f"retrieval_final_L8_D256/{f.name}")
    art.add_file(str(out))
    run.log_artifact(art)
    print(run.url)
    run.finish()


if __name__ == "__main__":
    main()
