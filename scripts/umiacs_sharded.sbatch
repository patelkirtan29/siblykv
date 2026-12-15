#!/bin/bash
# Sharded decode attention across 2 (default) or 4 RTX A5000s on one Nexus node (NCCL), communication included.
# Submit from a login shell on Nexus, from the repo root:
#   sbatch scripts/umiacs_sharded.sbatch                               # default: 2 GPUs, all 64K recordings
#   sbatch scripts/umiacs_sharded.sbatch --replay results/sparse_decode/qwen7b1m_64k_pages/<x>_pages.pt --siblings 8 32
#   sbatch --gres=gpu:rtxa5000:4 --qos=high scripts/umiacs_sharded.sbatch --replay ...      # 4 GPUs
# GPU count: sbatch command-line options override the #SBATCH lines below, so --gres=gpu:rtxa5000:4 allocates 4
# (4 GPUs need --qos=high; medium caps at 2). torchrun then starts one rank per allocated GPU. NGPU=<k> in the
# environment (sbatch --export=ALL,NGPU=2 ...) runs only k ranks on a larger allocation; k must be >= 2 and
# <= the GPUs allocated. Any arguments are passed to scripts/bench_sharded.py (see its --help); without --replay
# the 64K recordings below are used. Writes results/bench_sharded/<gpu>_<ngpu>.csv unless --out is given.
#SBATCH --job-name=sibylkv-sharded
#SBATCH --partition=class
#SBATCH --account=class
#SBATCH --qos=medium
#SBATCH --gres=gpu:rtxa5000:2
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH --output=sibylkv-sharded-%j.out
set -euo pipefail
REPO=${SIBYL_HOME:-$SLURM_SUBMIT_DIR}
. "$REPO/scripts/umiacs_env.sh"
sibyl_load_python
export PYTHONUNBUFFERED=1 PATH="$SIBYL_ENV/bin:$PATH" OMP_NUM_THREADS=4
export NCCL_DEBUG=${NCCL_DEBUG:-WARN}
module load cuda/13.1.1 2>/dev/null || true   # nvcc for FlashInfer JIT (sibyl_fi_union, fp8)
export FLASHINFER_WORKSPACE_BASE=${TMPDIR:-/tmp}/flashinfer_$USER
cd "$REPO"
ts() { echo "[$(date +%H:%M:%S)] $*"; }

ts "job ${SLURM_JOB_ID:-?} on $(hostname)"
nvidia-smi --query-gpu=index,name,memory.used --format=csv,noheader | sed 's/^/  /'
HAVE=$(nvidia-smi --query-gpu=name --format=csv,noheader | wc -l | tr -d ' ')
NGPU=${NGPU:-$HAVE}
[ "$NGPU" -ge 2 ] || { echo "need >= 2 GPUs, NGPU=$NGPU" >&2; exit 1; }
[ "$NGPU" -le "$HAVE" ] || { echo "NGPU=$NGPU but only $HAVE GPUs allocated (sbatch --gres=gpu:rtxa5000:$NGPU)" >&2; exit 1; }
ts "running $NGPU ranks ($HAVE GPUs allocated)"
nvidia-smi topo -m | sed 's/^/  /' || true     # PCIe vs NVLink between the GPUs (affects comm_ms)

ARGS=("$@")
case " ${ARGS[*]-} " in
    *" --replay "*) ;;
    *) shopt -s nullglob
       REC=(results/sparse_decode/qwen7b1m_64k_pages/*_pages.pt)
       [ ${#REC[@]} -gt 0 ] || { echo "no recordings in results/sparse_decode/qwen7b1m_64k_pages/" >&2; exit 1; }
       ARGS=(--replay "${REC[@]}" "${ARGS[@]}") ;;
esac

"$SIBYL_ENV/bin/torchrun" --standalone --nproc_per_node="$NGPU" scripts/bench_sharded.py "${ARGS[@]}"
ts "done"
