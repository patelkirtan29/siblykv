#!/bin/bash
# Kernel race on one Zaratan H100: GPU kernel tests, then bench_kernels.py (--select pages --cuda-graphs) on each
# recorded selection file given as an argument (results/sparse_decode/<dir>/*_pages.pt). Billing on gpu-h100 is
# max(144 SU per GPU-hour, 6 SU per CPU-hour, 1.125 SU per GB-hour): this job is 144 SU per hour of run time.
#   sbatch scripts/zaratan_h100_race.sbatch results/sparse_decode/qwen7b1m_128k_shared_pages/*_pages.pt ...
# Uses $VENV_TAR (default ~/venv_h100.tar: the project venv plus flashinfer-python 0.7.6 with its prebuilt sm90a
# kernels, ninja, pytest), unpacked to node-local disk. Kept in $HOME: the class scratch group quota is shared.
#SBATCH --job-name=sibylkv-h100
#SBATCH --account=cmsc828-class
#SBATCH --partition=gpu-h100
#SBATCH --nodes=1
#SBATCH --gpus=h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=sibylkv-h100-%j.out
set -uo pipefail
P=${SIBYL_PROJECT:-/scratch/zt1/project/cmsc828/user/kpatel3/sibylkv}
ts() { echo "[$(date +%H:%M:%S)] $*"; }
module load python/3.10.10 >/dev/null 2>&1
module load cuda/12.3.0 >/dev/null 2>&1 || module load cuda >/dev/null 2>&1   # nvcc for FlashInfer's JIT
unset PYTHONPATH
LOCAL=${TMPDIR:-/tmp}/sibyl_h100_${SLURM_JOB_ID}; mkdir -p "$LOCAL"
trap 'rm -rf "$LOCAL"' EXIT
ts "job $SLURM_JOB_ID on $(hostname): $(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader | head -1)"
VENV_TAR=${VENV_TAR:-$HOME/venv_h100.tar}
ts "unpacking $VENV_TAR"; tar -C "$LOCAL" -xf "$VENV_TAR"; ts "unpacked"
PY="$LOCAL/venv/bin/python"
export PATH="$LOCAL/venv/bin:$PATH" PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1
export FLASHINFER_WORKSPACE_BASE="$LOCAL/flashinfer" TRITON_CACHE_DIR="$LOCAL/triton"
cd "$P"
"$PY" -c "import torch, triton, flashinfer; print('torch', torch.__version__, 'cuda', torch.version.cuda, 'triton', triton.__version__, 'flashinfer', flashinfer.__version__)"

ts "kernel tests"
"$PY" -X faulthandler -m pytest -q -p no:cacheprovider tests/test_indexer_kernel.py tests/test_select.py \
    tests/test_union_decode.py tests/test_paged.py tests/test_baselines.py > "$LOCAL/pytest.log" 2>&1
status=$?
grep -vE "^\s*$" "$LOCAL/pytest.log" | tail -40
ts "pytest exit $status"
if [ "$status" != 0 ]; then ts "kernel tests FAILED ($status): not timing"; exit 1; fi

mkdir -p results/bench_kernels
for f in "$@"; do
    name=$(basename "$(dirname "$f")")
    out="results/bench_kernels/h100_${name#qwen7b1m_}_pages_graphs.csv"
    ts "race: $f -> $out"
    "$PY" scripts/bench_kernels.py --replay "$f" --select pages --cuda-graphs --out "$out" 2>&1 | grep -vE "^\s*$" | tail -3 \
        || ts "race on $f failed"
done
ts "done"
