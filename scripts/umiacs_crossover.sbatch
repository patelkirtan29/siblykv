#!/bin/bash
# The crossover grid of scripts/zaratan_crossover.sbatch on Nexus RTX A5000s (PCIe), for the A5000 vs H100
# comparison: same benches, same flags, same CSV columns; writes results/crossover/a5000_w<d>.csv.
# Submit from a login shell on Nexus, from the repo root:
#   sbatch scripts/umiacs_crossover.sbatch                                          # d = 1
#   sbatch --gres=gpu:rtxa5000:2 scripts/umiacs_crossover.sbatch                     # d = 2
#   sbatch --gres=gpu:rtxa5000:4 --qos=high scripts/umiacs_crossover.sbatch          # d = 4 (medium caps at 2)
#   sbatch --gres=gpu:rtxa5000:2 --time=00:20:00 scripts/umiacs_crossover.sbatch --quick     # smoke test
# Arguments and environment (METHOD, BUDGET_FRAC, WARMUP, ITERS, OUT) as in zaratan_crossover.sbatch:
#   [--quick] [LENGTHS 65536,131072,262144] [SIBLINGS 4,8,16,32] [OVERLAPS low,mid,high] [KV_DTYPES bf16,fp8_token_head]
# 256K BF16 fits on one 24 GB A5000 here (model-free: one layer's prefix KV, 0.5 GB), so every cell runs.
#SBATCH --job-name=sibylkv-xover
#SBATCH --partition=class
#SBATCH --account=class
#SBATCH --qos=medium
#SBATCH --gres=gpu:rtxa5000:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH --output=sibylkv-xover-%j.out
set -uo pipefail
REPO=${SIBYL_HOME:-$SLURM_SUBMIT_DIR}
. "$REPO/scripts/umiacs_env.sh"
sibyl_load_python
ts() { echo "[$(date +%H:%M:%S)] $*"; }
QUICK=0
if [ "${1-}" = "--quick" ]; then QUICK=1; shift; fi
if [ "$QUICK" = 1 ]; then
    LENGTHS=${1:-65536}; SIBLINGS=${2:-4,32}; OVERLAPS=${3:-low,high}; KVS=${4:-bf16,fp8_token_head}
    WARMUP=${WARMUP:-2}; ITERS=${ITERS:-5}; SUFFIX=_quick
else
    LENGTHS=${1:-65536,131072,262144}; SIBLINGS=${2:-4,8,16,32}; OVERLAPS=${3:-low,mid,high}
    KVS=${4:-bf16,fp8_token_head}; WARMUP=${WARMUP:-5}; ITERS=${ITERS:-20}; SUFFIX=
fi
METHOD=${METHOD:-sibyl_fi_union}
BUDGET_FRAC=${BUDGET_FRAC:-0.03125}
PY="$SIBYL_ENV/bin/python"
export PYTHONUNBUFFERED=1 PATH="$SIBYL_ENV/bin:$PATH" OMP_NUM_THREADS=4 NCCL_DEBUG=${NCCL_DEBUG:-WARN}
module load cuda/13.1.1 2>/dev/null || true   # nvcc for FlashInfer JIT (sibyl_fi_union, fp8)
export FLASHINFER_WORKSPACE_BASE=${TMPDIR:-/tmp}/flashinfer_$USER   # JIT cache on node-local disk, not the 30 GB home
cd "$REPO"

D=$(nvidia-smi --query-gpu=name --format=csv,noheader | wc -l | tr -d ' ')
ts "job ${SLURM_JOB_ID:-?} on $(hostname): $D x $(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader | head -1)"
[ "$D" -ge 1 ] || { echo "no GPU visible" >&2; exit 1; }
nvidia-smi topo -m | sed 's/^/  /' || true     # PCIe topology between the A5000s: drives comm_ms

ts "GPU tests"
LOG=${TMPDIR:-/tmp}/sibyl_xover_pytest_${SLURM_JOB_ID:-$$}.log
"$PY" -X faulthandler -m pytest -q -p no:cacheprovider tests/test_synth_select.py tests/test_sharded_fi_union.py \
    tests/test_sharded_bench.py tests/test_union_decode.py tests/test_lse_merge.py tests/test_baselines.py \
    tests/test_kv_fp8.py tests/test_select.py tests/test_indexer_kernel.py tests/test_paged.py > "$LOG" 2>&1
status=$?
grep -vE "^\s*$" "$LOG" | tail -40
ts "pytest exit $status"
if [ "$status" != 0 ]; then ts "GPU tests FAILED ($status): not timing"; exit 1; fi

LEVELS=(); FACTORS=()
for o in ${OVERLAPS//,/ }; do
    case "$o" in low|mid|high) LEVELS+=("$o") ;; *) FACTORS+=("$o") ;; esac
done
OV_ARGS=()
[ ${#LEVELS[@]} -gt 0 ] && OV_ARGS+=(--overlap "${LEVELS[@]}")
[ ${#FACTORS[@]} -gt 0 ] && OV_ARGS+=(--union-factor "${FACTORS[@]}")
OUT=${OUT:-results/crossover/a5000_w${D}${SUFFIX}.csv}
mkdir -p "$(dirname "$OUT")"
COMMON=(--prefix-lens ${LENGTHS//,/ } --siblings ${SIBLINGS//,/ } "${OV_ARGS[@]}" --kv-dtype ${KVS//,/ }
        --budget-frac "$BUDGET_FRAC" --layers 0 --select pages --cuda-graphs --warmup "$WARMUP" --iters "$ITERS"
        --out "$OUT")
ts "grid d=$D: lengths $LENGTHS | siblings $SIBLINGS | overlaps $OVERLAPS | kv $KVS | $METHOD -> $OUT"
if [ "$D" = 1 ]; then
    "$PY" scripts/bench_kernels.py --methods "$METHOD" "${COMMON[@]}"
else
    "$SIBYL_ENV/bin/torchrun" --standalone --nproc_per_node="$D" scripts/bench_sharded.py --method "$METHOD" \
        --fused-merge "${COMMON[@]}"
fi
status=$?
ts "grid exit $status"
exit $status
