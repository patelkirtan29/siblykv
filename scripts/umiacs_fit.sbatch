#!/bin/bash
# Task S2: does each scheduler option fit in memory? (scripts/measure_fit.py) on UMIACS Nexus A5000s.
# All combos run sequentially in ONE process: the model is loaded once, the prefill runs once per prefix length
# (parked on the CPU, copied back per combo), and the CUDA cache is emptied between combos. The GPU count is set
# at submit time; the class QOS caps GPUs per job (default 1, medium 2, high 4):
#   sbatch scripts/umiacs_fit.sbatch 65536:4:bf16 65536:4:fp8 ...                                  # 1 GPU
#   sbatch --qos=medium --gres=gpu:rtxa5000:2 scripts/umiacs_fit.sbatch 131072:16:fp8 ...
#   sbatch --qos=high   --gres=gpu:rtxa5000:4 scripts/umiacs_fit.sbatch 262144:32:int4_kc ...
# With no arguments it runs the full Step 1 grid {64K,128K,256K} x {4,16,32} x {bf16,fp8,int4_kc}.
# Env: FIT_MODEL (default Qwen/Qwen2.5-7B-Instruct-1M), FIT_SKIP ("0 1 27"), FIT_STEPS (16), FIT_OUT,
#      FIT_PREFILL (bf16 | quant; default bf16). quant = quantize-as-you-write prefill for fp8/int4_kc combos: no
#      bf16 prefix on the GPU and nothing parked on the CPU, so host RAM is just the model load (--mem=32G is enough):
#   FIT_PREFILL=quant sbatch --mem=32G scripts/umiacs_fit.sbatch 131072:16:fp8 131072:16:int4_kc
#SBATCH --job-name=sibylkv-fit
#SBATCH --partition=class
#SBATCH --account=class
#SBATCH --qos=default
#SBATCH --gres=gpu:rtxa5000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --output=sibylkv-fit-%j.out
set -euo pipefail
REPO=${SIBYL_HOME:-$SLURM_SUBMIT_DIR}
. "$REPO/scripts/umiacs_env.sh"
sibyl_load_python
export HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
cd "$REPO"
COMBOS=("$@")
if [ ${#COMBOS[@]} -eq 0 ]; then
    for L in 65536 131072 262144; do for n in 4 16 32; do for p in bf16 fp8 int4_kc; do
        COMBOS+=("$L:$n:$p"); done; done; done
fi
GPUS=$(nvidia-smi -L | wc -l)
echo "[$(date +%H:%M:%S)] job ${SLURM_JOB_ID:-?} on $(hostname): $GPUS x $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1); ${#COMBOS[@]} combos"
OUT_ARGS=()
[ -n "${FIT_OUT:-}" ] && OUT_ARGS=(--out "$FIT_OUT")
# shellcheck disable=SC2086
"$SIBYL_ENV/bin/python" scripts/measure_fit.py --model "${FIT_MODEL:-Qwen/Qwen2.5-7B-Instruct-1M}" --gpus "$GPUS" \
    --skip-layers ${FIT_SKIP:-0 1 27} --steps "${FIT_STEPS:-16}" --prefill "${FIT_PREFILL:-bf16}" \
    ${OUT_ARGS[@]+"${OUT_ARGS[@]}"} --combos "${COMBOS[@]}"
