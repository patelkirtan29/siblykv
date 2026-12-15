#!/bin/bash
# Run any repo script on one Nexus RTX A5000:  sbatch scripts/umiacs_run.sbatch scripts/<script>.py [args]
#SBATCH --job-name=sibylkv-run
#SBATCH --partition=class
#SBATCH --account=class
#SBATCH --qos=default
#SBATCH --gres=gpu:rtxa5000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output=sibylkv-run-%j.out
set -euo pipefail
REPO=${SIBYL_HOME:-$SLURM_SUBMIT_DIR}
. "$REPO/scripts/umiacs_env.sh"
sibyl_load_python
export HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 PATH="$SIBYL_ENV/bin:$PATH"
module load cuda/13.1.1 2>/dev/null || true   # nvcc for FlashInfer JIT
export FLASHINFER_WORKSPACE_BASE=${TMPDIR:-/tmp}/flashinfer_$USER
cd "$REPO"
echo "[$(date +%H:%M:%S)] job $SLURM_JOB_ID on $(hostname): $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
"$SIBYL_ENV/bin/python" "$@"
