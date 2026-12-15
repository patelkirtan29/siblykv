#!/bin/bash
# Decode-step latency on real selections, Zaratan, one A100: the Zaratan counterpart of umiacs_bench.sbatch.
# Replays the saved selections of <name> (a sweep with save_selections: true), then the shard replay and the
# indexer benchmark, then the analysis. A100 timings are not comparable with A5000 ones: compare modes
# within one GPU type.
#   1) sbatch --array=0 scripts/zaratan_sweep.sbatch configs/sweeps/bench_selections.json
#   2) sbatch --dependency=afterok:<job id of 1> scripts/zaratan_bench.sbatch bench_selections
# Resumable: runs already in bench/replay.csv and bench/shards.csv are skipped, as is an existing indexer.csv.
# Teammates: export SIBYL_PROJECT and SIBYL_HF_HOME first (see zaratan_sweep.sbatch).
#SBATCH --job-name=sibylkv-bench
#SBATCH --account=cmsc828-class
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --gpus=a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=sibylkv-bench-%j.out

set -euo pipefail
NAME=${1:?usage: sbatch scripts/zaratan_bench.sbatch <sweep name with save_selections>}
P=${SIBYL_PROJECT:-/scratch/zt1/project/cmsc828/user/vpuranam/sibylkv-project}
ts() { echo "[$(date +%H:%M:%S)] $*"; }

module load python/3.10.10
unset PYTHONPATH
LOCAL=${TMPDIR:-/tmp}/sibyl_bench_${SLURM_JOB_ID}; mkdir -p "$LOCAL"
trap 'rm -rf "$LOCAL"' EXIT
ts "unpacking venv"; tar -C "$LOCAL" -xf "$P/venv.tar"; ts "unpacked"
PY="$LOCAL/venv/bin/python"

GPU=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)
ts "job ${SLURM_JOB_ID:-?} on $(hostname), GPU: $GPU"
case "$GPU" in *A100*) ;; *) echo "expected an A100 for comparable results, got '$GPU'" >&2; exit 1 ;; esac
nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv | sed 's/^/  /'

cd "$P"
export PYTHONUNBUFFERED=1
rc=0
"$PY" scripts/bench_decode.py --replay "results/sweeps/$NAME" --shards 2 4 8 --indexer || rc=$?
ts "replay exit code $rc"
[ "$rc" = 0 ] && { "$PY" scripts/analyze_bench.py "$NAME" || rc=$?; }
exit $rc
