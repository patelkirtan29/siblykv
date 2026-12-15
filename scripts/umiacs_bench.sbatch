#!/bin/bash
# Decode-step latency on real selections, UMIACS Nexus, one RTX A5000 (same partition/QoS as the sweeps).
# 1) save selections:  sbatch scripts/umiacs_sweep.sbatch configs/sweeps/bench_selections.json
# 2) replay them:      sbatch --dependency=afterok:<job id of 1> scripts/umiacs_bench.sbatch bench_selections
# Also times token-range shards of every saved selection (bench/shards.csv) and the batched vs
# per-request indexer (bench/indexer.csv).
# Resumable: runs already in bench/replay.csv and bench/shards.csv are skipped, as is an existing indexer.csv. Timings need the GPU to itself, so the
# script refuses to start while another of your jobs shares the node.
#SBATCH --job-name=sibylkv-bench
#SBATCH --partition=class
#SBATCH --account=class
#SBATCH --qos=default
#SBATCH --gres=gpu:rtxa5000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=sibylkv-bench-%j.out

set -euo pipefail
NAME=${1:?usage: sbatch scripts/umiacs_bench.sbatch <sweep name with save_selections>}
REPO=${SIBYL_HOME:-$SLURM_SUBMIT_DIR}
. "$REPO/scripts/umiacs_env.sh"
SIBYL_HOME=$REPO
PY="$SIBYL_ENV/bin/python"
ts() { echo "[$(date +%H:%M:%S)] $*"; }

ts "job ${SLURM_JOB_ID:-?} on $(hostname)"
sibyl_load_python
GPU=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)
ts "GPU: $GPU"
case "$GPU" in *A5000*) ;; *) echo "expected an RTX A5000 for comparable results, got '$GPU'" >&2; exit 1 ;; esac
OTHERS=$(squeue -h -u "$USER" -t R -w "$(hostname -s)" -o %i 2>/dev/null | grep -vx "${SLURM_JOB_ID:-}" || true)
if [ -n "$OTHERS" ]; then
    echo "other jobs of yours are running on this node ($OTHERS); they would distort the timings. Resubmit later." >&2
    exit 1
fi
nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv | sed 's/^/  /'

cd "$REPO"
export PYTHONUNBUFFERED=1
rc=0
"$PY" scripts/bench_decode.py --replay "results/sweeps/$NAME" --shards 2 4 8 --indexer || rc=$?
ts "replay exit code $rc"
[ "$rc" = 0 ] && { "$PY" scripts/analyze_bench.py "$NAME" || rc=$?; }
exit $rc
