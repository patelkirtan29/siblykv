#!/bin/bash
# SibylKV overlap sweep on UMIACS Nexus: one RTX A5000, class partition, default QoS.
# Prerequisite (once, login node):  bash scripts/umiacs_setup.sh check && bash scripts/umiacs_setup.sh install
# Submit from the repo root:
#   sbatch scripts/umiacs_sweep.sbatch configs/sweeps/overlap_smoke_umiacs.json          # smoke first
#   sbatch --time=12:00:00 scripts/umiacs_sweep.sbatch configs/sweeps/overlap_main.json   # after smoke checks pass
#   sbatch --array=0-1 --time=... scripts/umiacs_sweep.sbatch <spec>    # 2 shards in parallel (class limit: 4 GPUs total)
# Re-submitting the same command resumes (finished runs skipped). Paths: scripts/umiacs_env.sh.
#SBATCH --job-name=sibylkv-sweep
#SBATCH --partition=class
#SBATCH --account=class
#SBATCH --qos=default
#SBATCH --gres=gpu:rtxa5000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --signal=TERM@120
#SBATCH --output=sibylkv-sweep-%A_%a.out

set -euo pipefail
SPEC=${1:?usage: sbatch scripts/umiacs_sweep.sbatch <sweep.json>}
NSHARDS=$(( ${SLURM_ARRAY_TASK_MAX:-0} + 1 ))
SHARD=${SLURM_ARRAY_TASK_ID:-0}
REPO=${SIBYL_HOME:-$SLURM_SUBMIT_DIR}
. "$REPO/scripts/umiacs_env.sh"
SIBYL_HOME=$REPO
PY="$SIBYL_ENV/bin/python"
ts() { echo "[$(date +%H:%M:%S)] $*"; }

ts "job ${SLURM_JOB_ID:-?} task $SHARD/$NSHARDS on $(hostname)"
[ -x "$PY" ] || { echo "no venv at $SIBYL_ENV; run scripts/umiacs_setup.sh install" >&2; exit 1; }
sibyl_load_python   # the venv's interpreter links to this module's Python
GPU=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)
ts "GPU: $GPU"
case "$GPU" in *A5000*) ;; *) echo "expected an RTX A5000 for comparable results, got '$GPU'" >&2; exit 1 ;; esac

export HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1   # model must be pre-downloaded by umiacs_setup.sh
cd "$REPO"
NAME=$("$PY" -c "import json,sys; print(json.load(open(sys.argv[1]))['name'])" "$SPEC")
MON_DIR="$REPO/results/sweeps/$NAME/gpu_monitor"; mkdir -p "$MON_DIR"
# One job per sweep shard: an accidental second submission exits instead of duplicating work.
# The lock names its job; it counts only while that job is still in the queue, so stale locks are ignored.
LOCK="$REPO/results/sweeps/$NAME/.lock_shard${SHARD}_of${NSHARDS}"
if [ -f "$LOCK" ]; then
    OTHER=$(cat "$LOCK")
    if [ -n "$OTHER" ] && [ "$OTHER" != "${SLURM_JOB_ID:-}" ] && squeue -h -j "$OTHER" 2>/dev/null | grep -q .; then
        echo "job $OTHER is already running shard $SHARD/$NSHARDS of $NAME; exiting" >&2
        exit 0
    fi
fi
echo "${SLURM_JOB_ID:-local}" > "$LOCK"
MON="$MON_DIR/${SLURM_JOB_ID:-local}_${SHARD}.csv"
# device-level memory (includes CUDA context and allocator cache) every 2 s, as a cross-check of the
# per-run torch peaks that measure_overlap.py records
nvidia-smi --query-gpu=timestamp,memory.used,memory.total,utilization.gpu --format=csv,noheader,nounits -l 2 > "$MON" &
MON_PID=$!
trap 'kill $MON_PID 2>/dev/null || true; [ "$(cat "$LOCK" 2>/dev/null)" = "${SLURM_JOB_ID:-local}" ] && rm -f "$LOCK"' EXIT

T0=$(date +%s)
rc=0
srun "$PY" scripts/run_sweep.py "$SPEC" --shard "$SHARD/$NSHARDS" --root "$REPO/results/sweeps" --in-process || rc=$?
kill $MON_PID 2>/dev/null || true
ts "sweep exit code $rc after $(( $(date +%s) - T0 )) s"
awk -F', ' '{ if ($2 + 0 > m) m = $2 + 0; t = $3 } END { if (NR) printf "[nvidia-smi] peak memory.used %d MiB of %d MiB\n", m, t }' "$MON"

if [ "$NSHARDS" = 1 ]; then   # with several shards, analyse once all are done
    "$PY" scripts/analyze_overlap.py "$NAME" --root "$REPO/results/sweeps" || rc=$?
fi
exit $rc
