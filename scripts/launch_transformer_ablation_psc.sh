#!/bin/bash
# Run ON a Bridges-2 login node. Submits the smoke test, then the training array
# (parallel, one v100-32 per task) that only starts if the smoke test succeeds.
# Tasks 0-4 = original five depth/heads runs; 5-6 = ADDITIONAL width ablation (d_model 64/192).
# Usage: launch_transformer_ablation_psc.sh CODE_DIR PROJECT_ROOT GIT_COMMIT [ARRAY_SPEC, default 0-6]
set -euo pipefail
CODE_DIR=$(realpath "$1"); PROJECT_ROOT=$(realpath "$2"); GIT_COMMIT=$3; ARRAY=${4:-0-6}
TAG=$(date +%Y%m%d_%H%M%S)
OUT_BASE="$PROJECT_ROOT/results/transformer_depth_heads_$TAG"
[[ -e "$OUT_BASE" ]] && { echo "exists: $OUT_BASE"; exit 1; }
mkdir -p "$OUT_BASE/logs"
EXP="ALL,MODE=smoke,CODE_DIR=$CODE_DIR,PROJECT_ROOT=$PROJECT_ROOT,OUT_BASE=$OUT_BASE,GIT_COMMIT=$GIT_COMMIT"
SMOKE=$(sbatch --parsable --time=00:45:00 --job-name=tfm-smoke --export="$EXP" \
  --output="$OUT_BASE/logs/smoke-%j.log" "$CODE_DIR/scripts/transformer_ablation.sbatch")
TRAIN=$(sbatch --parsable --dependency=afterok:$SMOKE --array=$ARRAY --export="${EXP/MODE=smoke/MODE=train}" \
  --output="$OUT_BASE/logs/train-%A_%a.log" "$CODE_DIR/scripts/transformer_ablation.sbatch")
echo "OUT_BASE=$OUT_BASE"; echo "SMOKE_JOB=$SMOKE"; echo "TRAIN_ARRAY=$TRAIN"
