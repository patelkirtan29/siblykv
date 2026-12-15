#!/bin/bash
# Filled in for vpuranam (account cmsc828-class, .venv built with Python 3.10.10). Runs an overlap sweep as a SLURM job array; task i runs
# shard i/N (disjoint runs). Re-submitting resumes: finished runs are skipped, failed/interrupted re-run.
#
#   sbatch --array=0 scripts/zaratan_sweep.sbatch configs/sweeps/overlap_smoke.json
#   sbatch --array=0-3 --time=04:00:00 scripts/zaratan_sweep.sbatch configs/sweeps/overlap_main.json
#
# One-time, on a login node (see the script header):  bash scripts/zaratan_stage_venv.sh <your venv>
# and download the model into HF_HOME:  HF_HOME=<same path as below> <venv>/bin/huggingface-cli download Qwen/Qwen2.5-1.5B-Instruct
#SBATCH --job-name=sibylkv-sweep
#SBATCH --account=cmsc828-class
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --gpus=a100:1             # Zaratan requires a GPU type; a100 = a full 40 GB A100 (not a MIG slice)
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:00:00            # short limits schedule sooner; raise per sweep with sbatch --time
#SBATCH --signal=TERM@120          # SIGTERM 2 min before the limit -> current run marked interrupted
#SBATCH --output=sibylkv-sweep-%A_%a.out

set -euo pipefail
SPEC=${1:?usage: sbatch --array=0-(N-1) scripts/zaratan_sweep.sbatch <sweep.json>}
NSHARDS=$(( ${SLURM_ARRAY_TASK_MAX:-0} + 1 ))
SHARD=${SLURM_ARRAY_TASK_ID:-0}
# Teammates: export SIBYL_PROJECT (your copy of the repo) and SIBYL_HF_HOME (your model cache) before sbatch.
P=${SIBYL_PROJECT:-/scratch/zt1/project/cmsc828/user/vpuranam/sibylkv-project}
ts() { echo "[$(date +%H:%M:%S)] $*"; }

module load python/3.10.10         # the same Python the venv was built with (see pyvenv.cfg)
unset PYTHONPATH                   # the module's spack packages would shadow the venv's (see zaratan_stage_venv.sh)

# Unpack the venv onto node-local disk: imports from /scratch cost minutes per process.
LOCAL=${TMPDIR:-/tmp}/sibyl_${SLURM_JOB_ID}_${SHARD}; mkdir -p "$LOCAL"
trap 'rm -rf "$LOCAL"' EXIT
ts "unpacking venv"; tar -C "$LOCAL" -xf "$P/venv.tar"; ts "unpacked"
PY="$LOCAL/venv/bin/python"        # call directly: the copy's activate/console scripts point elsewhere

export HF_HOME=${SIBYL_HF_HOME:-/scratch/zt1/project/cmsc828/user/vpuranam/hf}   # pre-downloaded on a login node
export HF_HUB_OFFLINE=1            # compute nodes have no internet
export PYTHONUNBUFFERED=1

cd "$P"
ts "starting shard $SHARD/$NSHARDS of $SPEC"
# --in-process: imports + model load once per task, not once per config.
srun "$PY" scripts/run_sweep.py "$SPEC" --shard "$SHARD/$NSHARDS" --root "$P/results/sweeps" --in-process
ts "done"
# Afterwards (CPU is fine):  python scripts/analyze_overlap.py overlap_main --root $P/results/sweeps
