#!/bin/bash
# Run ON a Bridges-2 login node. Submits the smoke test, then a 5-task array (%1,
# one GPU at a time, same v100-32 type) that only starts if the smoke test succeeds.
# Usage: launch_transformer_ablation_psc.sh CODE_DIR PROJECT_ROOT GIT_COMMIT
set -euo pipefail
CODE_DIR=$(realpath "$1"); PROJECT_ROOT=$(realpath "$2"); GIT_COMMIT=$3
TAG=$(date +%Y%m%d_%H%M%S)
OUT_BASE="$PROJECT_ROOT/results/transformer_depth_heads_$TAG"
[[ -e "$OUT_BASE" ]] && { echo "exists: $OUT_BASE"; exit 1; }
mkdir -p "$OUT_BASE/logs"
EXP="ALL,MODE=smoke,CODE_DIR=$CODE_DIR,PROJECT_ROOT=$PROJECT_ROOT,OUT_BASE=$OUT_BASE,GIT_COMMIT=$GIT_COMMIT"
SMOKE=$(sbatch --parsable --time=00:45:00 --job-name=tfm-smoke --export="$EXP" \
  --output="$OUT_BASE/logs/smoke-%j.log" "$CODE_DIR/scripts/transformer_ablation.sbatch")
TRAIN=$(sbatch --parsable --dependency=afterok:$SMOKE --array=0-4%1 --export="${EXP/MODE=smoke/MODE=train}" \
  --output="$OUT_BASE/logs/train-%A_%a.log" "$CODE_DIR/scripts/transformer_ablation.sbatch")
echo "OUT_BASE=$OUT_BASE"; echo "SMOKE_JOB=$SMOKE"; echo "TRAIN_ARRAY=$TRAIN"
