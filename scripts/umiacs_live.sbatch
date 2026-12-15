#!/bin/bash
# Live attention-level scheduler run on 4 Nexus RTX A5000s (plan 2026-12-01-efficiency-scheduler.md, Option A):
# scripts/live_run.py launches each sibling group as its own process (scripts/group_worker.py, torchrun for
# d > 1) on the GPUs the scheduler picks, per policy, and writes results/live/<tag>/summary.json with measured
# makespan / GPU-seconds / step times next to the replay's predictions.
# Submit from a login shell on Nexus, from the repo root:
#   sbatch scripts/umiacs_live.sbatch                                         # default 8-group mix, below
#   sbatch scripts/umiacs_live.sbatch --policies ours,always_one --lam inf    # extra/overriding live_run.py args
#   sbatch scripts/umiacs_live.sbatch --dry-run                               # print the launch plan only
# Arguments are appended to the defaults below (argparse: a later flag wins), so any default can be overridden.
# The GPU tests for the group worker and placement run first; the job aborts if they fail.
#SBATCH --job-name=sibylkv-live
#SBATCH --partition=class
#SBATCH --account=class
#SBATCH --qos=high
#SBATCH --gres=gpu:rtxa5000:4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=sibylkv-live-%j.out
set -uo pipefail
REPO=${SIBYL_HOME:-$SLURM_SUBMIT_DIR}
. "$REPO/scripts/umiacs_env.sh"
sibyl_load_python
ts() { echo "[$(date +%H:%M:%S)] $*"; }
PY="$SIBYL_ENV/bin/python"
export PYTHONUNBUFFERED=1 PATH="$SIBYL_ENV/bin:$PATH" OMP_NUM_THREADS=2 NCCL_DEBUG=${NCCL_DEBUG:-WARN}
module load cuda/13.1.1 2>/dev/null || true   # nvcc for FlashInfer JIT (sibyl_fi_union, fp8)
export FLASHINFER_WORKSPACE_BASE=${TMPDIR:-/tmp}/flashinfer_$USER   # JIT cache on node-local disk, not the 30 GB home
cd "$REPO"

D=$(nvidia-smi --query-gpu=name --format=csv,noheader | wc -l | tr -d ' ')
ts "job ${SLURM_JOB_ID:-?} on $(hostname): $D x $(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader | head -1)"
ts "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES-unset}"
[ "$D" -ge 4 ] || { echo "need 4 GPUs, see $D (sbatch --gres=gpu:rtxa5000:4 --qos=high)" >&2; exit 1; }
nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv,noheader | sed 's/^/  /'
nvidia-smi topo -m | sed 's/^/  /' || true     # PCIe topology between the A5000s: drives comm_ms

ts "GPU tests"
TESTS=(tests/test_placement.py tests/test_live_run.py tests/test_synth_select.py tests/test_sharded_fi_union.py
       tests/test_lse_merge.py tests/test_kv_fp8.py tests/test_select.py)
if [ -f tests/test_group_worker.py ]; then
    TESTS=(tests/test_group_worker.py "${TESTS[@]}")
else
    echo "tests/test_group_worker.py missing: the group worker is untested on GPU" >&2; exit 1
fi
LOG=${TMPDIR:-/tmp}/sibyl_live_pytest_${SLURM_JOB_ID:-$$}.log
"$PY" -X faulthandler -m pytest -q -p no:cacheprovider "${TESTS[@]}" > "$LOG" 2>&1
status=$?
grep -vE "^\s*$" "$LOG" | tail -40
ts "pytest exit $status"
if [ "$status" != 0 ]; then ts "GPU tests FAILED ($status): not running"; exit 1; fi

WORKLOAD=${WORKLOAD:-65536:4:high,65536:32:low,131072:8:high,131072:32:low,262144:4:high,262144:32:low,262144:16:mid,131072:16:mid}
ts "live run: $WORKLOAD"
"$PY" scripts/live_run.py --cost results/scheduler/cost_a5000_xover.json --fit results/scheduler/fit_a5000.jsonl \
    --workload "$WORKLOAD" --pool 4 --policies ours,length_rule,always_split --lam 0 --accuracy-ok bf16,fp8 \
    --steps 512 --outdir results/live/a5000_mix8 --torchrun "$SIBYL_ENV/bin/torchrun" "$@"
status=$?
ts "live run exit $status"
exit $status
