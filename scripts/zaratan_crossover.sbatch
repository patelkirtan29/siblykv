#!/bin/bash
# 1-GPU vs split crossover grid on Zaratan H100s (efficiency scheduler, Task A). Model-free: random prefix KV and
# synthetic sibling selections with a controlled union factor (sibylkv/synth_select.py), so no recordings needed.
# d = GPUs allocated: d=1 runs scripts/bench_kernels.py, d>1 runs scripts/bench_sharded.py under torchrun (one rank
# per GPU, NCCL). One python process loops over the whole grid (lengths x siblings x overlaps x kv dtypes) and writes
# results/crossover/h100_w<d>.csv (h100_w<d>_quick.csv with --quick). GPU tests run first; the grid is skipped if they
# fail. Billing on gpu-h100: 144 SU per GPU-hour, so a d=4 job costs 4x a d=1 job of the same length.
#   sbatch --gpus=h100:1 scripts/zaratan_crossover.sbatch                     # full default grid, d = 1
#   sbatch --gpus=h100:2 scripts/zaratan_crossover.sbatch                     # d = 2
#   sbatch --gpus=h100:4 scripts/zaratan_crossover.sbatch                     # d = 4
#   sbatch --gpus=h100:2 --time=00:20:00 scripts/zaratan_crossover.sbatch --quick     # smoke test
#   sbatch --gpus=h100:4 scripts/zaratan_crossover.sbatch 131072,262144 8,32 low,high,6 bf16
# Positional args (comma-separated; defaults in brackets):
#   LENGTHS   [65536,131072,262144]   (--quick: 65536)
#   SIBLINGS  [4,8,16,32]             (--quick: 4,32)
#   OVERLAPS  [low,mid,high]          low/mid/high = union factor 3.5/2/1.25 (clamped to n); a number X = union
#                                     factor X (row label uf<X>)       (--quick: low,high)
#   KV_DTYPES [bf16,fp8_token_head]   (fp8 on d>1 = the quantized-split baseline)
# Environment: METHOD (sibyl_fi_union; sibyl = Triton, bf16 only), BUDGET_FRAC (0.03125 = k 1/32 of pages per
# sibling), WARMUP/ITERS (5/20; --quick 2/5), OUT, SIBYL_PROJECT ($HOME/sibylkv_h100), VENV_TAR
# ($HOME/venv_h100.tar), FLASHINFER_CACHE / TRITON_CACHE (JIT caches, default under $HOME/.cache so later jobs reuse
# the compiled kernels instead of paying for the JIT again).
#SBATCH --job-name=sibylkv-xover
#SBATCH --account=cmsc828-class
#SBATCH --partition=gpu-h100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=sibylkv-xover-%j.out
set -uo pipefail
P=${SIBYL_PROJECT:-$HOME/sibylkv_h100}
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

module load python/3.10.10 >/dev/null 2>&1
module load cuda/12.3.0 >/dev/null 2>&1 || module load cuda >/dev/null 2>&1   # nvcc for FlashInfer's JIT
unset PYTHONPATH
LOCAL=${TMPDIR:-/tmp}/sibyl_xover_${SLURM_JOB_ID:-$$}; mkdir -p "$LOCAL"
trap 'rm -rf "$LOCAL"' EXIT
D=$(nvidia-smi --query-gpu=name --format=csv,noheader | wc -l | tr -d ' ')
ts "job ${SLURM_JOB_ID:-?} on $(hostname): $D x $(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader | head -1)"
[ "$D" -ge 1 ] || { echo "no GPU visible" >&2; exit 1; }
nvidia-smi topo -m | sed 's/^/  /' || true     # NVLink (NV#) vs PCIe (PIX/PXB/PHB/SYS) between the GPUs: drives comm_ms
VENV_TAR=${VENV_TAR:-$HOME/venv_h100.tar}
ts "unpacking $VENV_TAR"; tar -C "$LOCAL" -xf "$VENV_TAR" || { echo "cannot unpack $VENV_TAR" >&2; exit 1; }; ts "unpacked"
PY="$LOCAL/venv/bin/python"
export FLASHINFER_WORKSPACE_BASE=${FLASHINFER_CACHE:-$HOME/.cache/sibylkv_flashinfer_h100}
export TRITON_CACHE_DIR=${TRITON_CACHE:-$HOME/.cache/sibylkv_triton_h100}
mkdir -p "$FLASHINFER_WORKSPACE_BASE" "$TRITON_CACHE_DIR"
export PATH="$LOCAL/venv/bin:$PATH" PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4
export NCCL_DEBUG=${NCCL_DEBUG:-WARN}
cd "$P" || { echo "no project at $P" >&2; exit 1; }
"$PY" -c "import torch, triton, flashinfer; print('torch', torch.__version__, 'cuda', torch.version.cuda, 'triton', triton.__version__, 'flashinfer', flashinfer.__version__)"

ts "GPU tests"
"$PY" -X faulthandler -m pytest -q -p no:cacheprovider tests/test_synth_select.py tests/test_sharded_fi_union.py \
    tests/test_sharded_bench.py tests/test_union_decode.py tests/test_lse_merge.py tests/test_baselines.py \
    tests/test_kv_fp8.py tests/test_select.py tests/test_indexer_kernel.py tests/test_paged.py > "$LOCAL/pytest.log" 2>&1
status=$?
grep -vE "^\s*$" "$LOCAL/pytest.log" | tail -40
ts "pytest exit $status"
if [ "$status" != 0 ]; then ts "GPU tests FAILED ($status): not timing"; exit 1; fi

# OVERLAPS: named levels -> --overlap, numbers -> --union-factor
LEVELS=(); FACTORS=()
for o in ${OVERLAPS//,/ }; do
    case "$o" in low|mid|high) LEVELS+=("$o") ;; *) FACTORS+=("$o") ;; esac
done
OV_ARGS=()
[ ${#LEVELS[@]} -gt 0 ] && OV_ARGS+=(--overlap "${LEVELS[@]}")
[ ${#FACTORS[@]} -gt 0 ] && OV_ARGS+=(--union-factor "${FACTORS[@]}")
OUT=${OUT:-results/crossover/h100_w${D}${SUFFIX}.csv}
mkdir -p "$(dirname "$OUT")"
COMMON=(--prefix-lens ${LENGTHS//,/ } --siblings ${SIBLINGS//,/ } "${OV_ARGS[@]}" --kv-dtype ${KVS//,/ }
        --budget-frac "$BUDGET_FRAC" --layers 0 --select pages --cuda-graphs --warmup "$WARMUP" --iters "$ITERS"
        --out "$OUT")
ts "grid d=$D: lengths $LENGTHS | siblings $SIBLINGS | overlaps $OVERLAPS | kv $KVS | $METHOD -> $OUT"
if [ "$D" = 1 ]; then
    "$PY" scripts/bench_kernels.py --methods "$METHOD" "${COMMON[@]}"
else
    "$PY" -m torch.distributed.run --standalone --nproc_per_node="$D" scripts/bench_sharded.py --method "$METHOD" \
        --fused-merge "${COMMON[@]}"
fi
status=$?
ts "grid exit $status"
exit $status
