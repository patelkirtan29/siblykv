#!/bin/bash
# Phase B, Task 0a on UMIACS Nexus: FlashInfer smoke test on one RTX A5000.
#   sbatch scripts/umiacs_smoke.sbatch [smoke_baselines.py args]
#SBATCH --job-name=sibylkv-smoke
#SBATCH --partition=class
#SBATCH --account=class
#SBATCH --qos=default
#SBATCH --gres=gpu:rtxa5000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output=sibylkv-smoke-%j.out
set -euo pipefail
REPO=${SIBYL_HOME:-$SLURM_SUBMIT_DIR}
. "$REPO/scripts/umiacs_env.sh"
sibyl_load_python
module load cuda/13.1.1        # nvcc for FlashInfer's JIT; torch is built for CUDA 13.2
export PATH="$SIBYL_ENV/bin:$PATH"   # ninja (FlashInfer JIT) lives in the venv
export FLASHINFER_WORKSPACE_BASE=${TMPDIR:-/tmp}/flashinfer_$USER   # JIT cache on node-local disk, not the 30 GB home
cd "$REPO"
echo "[$(date +%H:%M:%S)] job $SLURM_JOB_ID on $(hostname): $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1); nvcc $(nvcc --version | tail -1)"
"$SIBYL_ENV/bin/python" scripts/smoke_baselines.py "$@"
