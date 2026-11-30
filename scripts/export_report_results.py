#!/usr/bin/env python
"""Collect Mae's Point3 Transformer ablation and retrieval results into report-ready tables.

    python scripts/export_report_results.py --out docs/report_results
    python scripts/export_report_results.py --out docs/report_results --wandb-project vector-sketch-classification [--wandb-entity TEAM]

Reads only files that are already committed:
  * ablation runs from git ref ``--ablation-ref`` (default origin/mae/transformer-depth-heads),
    docs/experiments/transformer_depth_heads_345/runs/*/{run_info,history}.json;
  * retrieval metrics from docs/experiments/retrieval_L6_H4_D128/{metrics,http_latency,real_backend_verification}.json.
Writes point3_ablation.csv, point3_ablation_history.csv, retrieval_point3.csv and summary.json.
All numbers are VALIDATION numbers (test split never used by these runs).

W&B: nothing is uploaded unless --wandb-project is given. Then each ablation run is logged as one
offline-reproducible run (per-epoch history + summary) in job_type "point3_ablation", and the
retrieval evaluation as one run in job_type "retrieval_eval". Run it yourself after `wandb login`.
"""
import argparse
import csv
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ABLATION_DIR = "docs/experiments/transformer_depth_heads_345/runs"
RUNS = ["L2_H4_D128", "L4_H4_D128", "L6_H4_D128", "L4_H2_D128", "L4_H8_D128",
        "width_extra_L4_H4_D64", "width_extra_L4_H4_D192"]
RETRIEVAL_DIR = ROOT / "docs/experiments/retrieval_L6_H4_D128"


def git_json(ref, path):
    out = subprocess.run(["git", "show", f"{ref}:{path}"], cwd=ROOT, capture_output=True, text=True, check=True)
    return json.loads(out.stdout)


def write_csv(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="docs/report_results")
    ap.add_argument("--ablation-ref", default="origin/mae/transformer-depth-heads")
    ap.add_argument("--wandb-project", default=None)
    ap.add_argument("--wandb-entity", default=None)
    a = ap.parse_args()
    out = ROOT / a.out
    out.mkdir(parents=True, exist_ok=True)

    ablation, history = [], []
    for r in RUNS:
        info = git_json(a.ablation_ref, f"{ABLATION_DIR}/{r}/run_info.json")
        hist = git_json(a.ablation_ref, f"{ABLATION_DIR}/{r}/history.json")
        best = max(hist, key=lambda e: e["valid"]["acc"])
        ablation.append(dict(
            run=r, family="width" if info["extra_width_ablation"] else "depth/heads",
            layers=info["layers"], heads=info["heads"], d_model=info["d_model"], ff_dim=info["ff_dim"],
            params=info["trainable_parameters"], epochs=info["epochs_completed"], best_epoch=info["best_epoch"],
            valid_top1=round(100 * info["best_valid_top1"], 2), valid_top5=round(100 * best["valid"]["top5_acc"], 2),
            valid_loss=round(best["valid"]["loss"], 4), train_top1=round(100 * best["train"]["acc"], 2),
            train_hours=round(info["training_seconds"] / 3600, 2), gpu=info["gpu"],
            peak_gpu_mem_gb=round(best.get("peak_gpu_memory_bytes", 0) / 1e9, 2), test_split_used=info["test_split_used"]))
        for e in hist:
            history.append(dict(run=r, epoch=e["epoch"], train_loss=round(e["train"]["loss"], 4),
                                train_top1=round(100 * e["train"]["acc"], 2), valid_loss=round(e["valid"]["loss"], 4),
                                valid_top1=round(100 * e["valid"]["acc"], 2), valid_top5=round(100 * e["valid"]["top5_acc"], 2)))
    write_csv(out / "point3_ablation.csv", ablation)
    write_csv(out / "point3_ablation_history.csv", history)

    m = json.loads((RETRIEVAL_DIR / "metrics.json").read_text())
    lat = json.loads((RETRIEVAL_DIR / "http_latency.json").read_text())
    ver = json.loads((RETRIEVAL_DIR / "real_backend_verification.json").read_text())
    rows = []
    for part, key in [("valid half B (reported)", "half_B_reported"), ("valid half A (tuning)", "half_A_tuning"),
                      ("valid full", "full_split")]:
        d = m[key]
        rows.append({"model": "Point3 L6_H4_D128", "split": part, "queries": d["n"], "database": "train (1725000 sketches)",
                     **{k: v for k, v in d["retrieval"].items()},
                     "classifier_top1": d["classifier"]["top1"], "knn_top1": d["knn"]["top1"],
                     "fused_top1": d["fused"]["top1"]})
    write_csv(out / "retrieval_point3.csv", rows)
    summary = dict(note="validation only; test split not used", ablation=ablation, retrieval_metrics=m,
                   http_latency=lat, real_backend_verification=ver)
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"wrote {out}/point3_ablation.csv, point3_ablation_history.csv, retrieval_point3.csv, summary.json")

    if a.wandb_project:
        upload_wandb(a, out, ablation, history, rows, m, ver)


def upload_wandb(a, out, ablation, history, rows, m, ver):
    """One W&B run per ablation config (per-epoch curves) + one retrieval run + one summary run with tables
    and the source JSON/CSV files as a versioned artifact. Values are copied from committed files, not recomputed."""
    import wandb
    ref_sha = subprocess.run(["git", "rev-parse", a.ablation_ref], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    head_sha = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    common = dict(project=a.wandb_project, entity=a.wandb_entity, reinit="finish_previous")
    prov = dict(source="exported from committed result files; no training or evaluation was rerun",
                ablation_git_ref=a.ablation_ref, ablation_git_sha=ref_sha, export_git_sha=head_sha,
                split="validation (test split not used)", dataset="QuickDraw 345 classes, 5000 train / 500 valid per class, seed 42")
    urls = {}
    for row in ablation:
        run = wandb.init(**common, name=f"point3_{row['run']}", job_type="point3_ablation",
                         group="point3_transformer_ablation", tags=["point3", "ablation", row["family"].replace("/", "-")],
                         notes=f"Point3 (stroke-3) Transformer {row['layers']}L/{row['heads']}H/d{row['d_model']}, "
                               f"10 epochs on Kaggle T4. Exported from {a.ablation_ref}.",
                         config={**{k: row[k] for k in ("layers", "heads", "d_model", "ff_dim", "params", "epochs", "gpu")}, **prov})
        for h in (h for h in history if h["run"] == row["run"]):
            run.log({k: v for k, v in h.items() if k != "run"}, step=h["epoch"])
        run.summary.update({k: row[k] for k in ("valid_top1", "valid_top5", "valid_loss", "train_top1",
                                                "best_epoch", "train_hours", "peak_gpu_mem_gb")})
        urls[run.name] = run.url
        run.finish()

    run = wandb.init(**common, name="retrieval_point3_L6_H4_D128", job_type="retrieval_eval", group="retrieval",
                     tags=["point3", "retrieval"], notes=m["protocol"],
                     config={**m["model"]["config"], "checkpoint_sha256": m["model"]["checkpoint_sha256"],
                             "database_size": m["database_size"], "database_split": m["database_split"], **prov})
    for row in rows:
        tag = {"valid half B (reported)": "halfB", "valid half A (tuning)": "halfA", "valid full": "full"}[row["split"]]
        run.summary.update({f"{tag}/{k}": v for k, v in row.items() if isinstance(v, (int, float))})
    lat = ver["latency_round_trip_ms"]
    run.summary.update({"latency/query_k5_p50_ms": lat["/query k=5 with strokes"]["p50"],
                        "latency/query_k5_p95_ms": lat["/query k=5 with strokes"]["p95"],
                        "latency/predict_p50_ms": lat["/predict"]["p50"]})
    run.log({"retrieval_table": wandb.Table(columns=list(rows[0]), data=[list(r.values()) for r in rows])})
    urls[run.name] = run.url
    run.finish()

    run = wandb.init(**common, name="point3_report_summary", job_type="report_summary", group="summary",
                     tags=["point3", "summary"], config=prov,
                     notes="Tables for the final report plus the exact source files as an artifact.")
    run.log({"point3_ablation_table": wandb.Table(columns=list(ablation[0]), data=[list(r.values()) for r in ablation]),
             "retrieval_table": wandb.Table(columns=list(rows[0]), data=[list(r.values()) for r in rows])})
    art = wandb.Artifact("point3_report_results", type="results",
                         description="Point3 ablation + retrieval results (validation only), exported from git",
                         metadata=prov)
    for f in sorted(out.glob("*")):
        art.add_file(str(f))
    for f in ["metrics.json", "grid.json", "prediction_settings.json", "http_latency.json",
              "real_backend_verification.json", "database_meta.json"]:
        if (RETRIEVAL_DIR / f).exists():
            art.add_file(str(RETRIEVAL_DIR / f), name=f"retrieval_L6_H4_D128/{f}")
    run.log_artifact(art)
    urls[run.name] = run.url
    run.finish()
    (out / "wandb_runs.json").write_text(json.dumps(urls, indent=2) + "\n")
    print(json.dumps(urls, indent=2))

if __name__ == "__main__":
    main()
