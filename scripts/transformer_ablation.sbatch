#!/bin/bash
# Stroke-3 Transformer depth/heads ablation on PSC Bridges-2.
# MODE=smoke  -> one smoke test (4L/4H); MODE=train -> array task i trains CONFIGS[i].
# Required --export: MODE, CODE_DIR, PROJECT_ROOT, OUT_BASE, GIT_COMMIT
#SBATCH --job-name=tfm-ablation
#SBATCH --account=cis260329p
#SBATCH --partition=GPU-shared
#SBATCH --gpus=v100-32:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=5
#SBATCH --time=10:00:00
set -euo pipefail
CONFIGS=(4:4 2:4 6:4 4:2 4:8)
module load pytorch/26.05-2.11-py3
export MPLBACKEND=Agg OMP_NUM_THREADS=4 PYTHONUNBUFFERED=1 TQDM_DISABLE=1 GIT_COMMIT GIT_DIRTY=false
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
if [[ "$MODE" == smoke ]]; then L=4; H=4; OUT="$OUT_BASE/smoke_L4_H4_seed42"
else C=${CONFIGS[$SLURM_ARRAY_TASK_ID]}; L=${C%:*}; H=${C#*:}; OUT="$OUT_BASE/L${L}_H${H}_seed42"; fi
echo "MODE=$MODE layers=$L heads=$H out=$OUT job=$SLURM_JOB_ID task=${SLURM_ARRAY_TASK_ID:-}"
python -u "$CODE_DIR/scripts/run_transformer_ablation.py" --mode "$MODE" \
  --layers "$L" --heads "$H" --seed 42 --project-root "$PROJECT_ROOT" --output-dir "$OUT"
