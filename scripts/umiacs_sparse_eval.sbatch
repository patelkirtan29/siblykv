#!/bin/bash
# Step 2 (sparse-decoding accuracy) on UMIACS Nexus: one RTX A5000, class partition.
#   sbatch scripts/umiacs_sparse_eval.sbatch configs/sparse_eval/smoke.json
#   sbatch --gres=gpu:rtxa5000:2 --time=04:00:00 scripts/umiacs_sparse_eval.sbatch configs/sparse_eval/qwen7b1m_128k.json
# (grids with "device_map": "auto" split the model over every GPU the job gets; the class limit is 4 GPUs)
#SBATCH --job-name=sibylkv-sparse
#SBATCH --partition=class
#SBATCH --account=class
#SBATCH --qos=default
#SBATCH --gres=gpu:rtxa5000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:30:00
#SBATCH --output=sibylkv-sparse-%j.out
set -euo pipefail
GRID=${1:?usage: sbatch scripts/umiacs_sparse_eval.sbatch <grid.json>}
REPO=${SIBYL_HOME:-$SLURM_SUBMIT_DIR}
. "$REPO/scripts/umiacs_env.sh"
sibyl_load_python
export HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
cd "$REPO"
echo "[$(date +%H:%M:%S)] job $SLURM_JOB_ID on $(hostname): $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
"$SIBYL_ENV/bin/python" scripts/run_sparse_eval.py "$GRID"
