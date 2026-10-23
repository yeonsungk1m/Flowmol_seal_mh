#!/bin/bash
# Evaluate val-best checkpoint on CPU (optionally log metrics to the training W&B run).
#
# Usage:
#   MODEL_DIR=runs/runs_fm3/fm3_baseline_4gpu_bdym62hw bash slurm/eval_cpu.sh
#   MODEL_DIR=runs/runs_fm3/fm3_seal_dynamic_4gpu_8cz2qelu N_MOLS=100 bash slurm/eval_cpu.sh
#   NO_LOGGING=1 MODEL_DIR=... bash slurm/eval_cpu.sh

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"
# shellcheck source=/dev/null
source "${REPO_ROOT}/setup/common_env.sh"
activate_flowmol_env
setup_wandb_env

MODEL_DIR="${MODEL_DIR:?MODEL_DIR is required}"
N_MOLS="${N_MOLS:-100}"
N_TIMESTEPS="${N_TIMESTEPS:-250}"
MAX_BATCH_SIZE="${MAX_BATCH_SIZE:-16}"
SEED="${SEED:-42}"
NO_LOGGING="${NO_LOGGING:-0}"
WANDB_PREFIX="${WANDB_PREFIX:-final_eval}"

# Force CPU + unbuffered logs
export CUDA_VISIBLE_DEVICES=""
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-${SLURM_CPUS_PER_TASK:-8}}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export NUMEXPR_NUM_THREADS="${NUMEXPR_NUM_THREADS:-1}"

OUT_DIR="${OUT_DIR:-${MODEL_DIR}/samples}"
OUT_STEM="${OUT_STEM:-val_best_cpu}"
OUTPUT_FILE="${OUTPUT_FILE:-${OUT_DIR}/${OUT_STEM}.sdf}"
mkdir -p "${OUT_DIR}"

echo "=============================================="
echo " FlowMol CPU eval (val-best checkpoint)"
echo " model_dir : ${MODEL_DIR}"
echo " n_mols    : ${N_MOLS}"
echo " timesteps : ${N_TIMESTEPS}"
echo " batch     : ${MAX_BATCH_SIZE}"
echo " output    : ${OUTPUT_FILE}"
echo " device    : CPU (CUDA_VISIBLE_DEVICES='')"
if [[ "${NO_LOGGING}" == "1" ]]; then
  echo " wandb     : disabled"
else
  echo " wandb     : entity=${WANDB_ENTITY:-<default>} project=${WANDB_PROJECT} mode=${WANDB_MODE} prefix=${WANDB_PREFIX}"
fi
echo "=============================================="

# Print selected checkpoint before eval (avoid SIGPIPE under pipefail)
python -u -m flowmol.model_utils.find_best_checkpoint "${MODEL_DIR}/checkpoints" --list > "${OUT_DIR}/val_best_candidates.txt"
head -10 "${OUT_DIR}/val_best_candidates.txt" || true
echo "full candidate list: ${OUT_DIR}/val_best_candidates.txt"

EXTRA_ARGS=()
if [[ "${NO_LOGGING}" != "1" ]]; then
  EXTRA_ARGS+=(--wandb --wandb_prefix "${WANDB_PREFIX}")
  export WANDB_MODE WANDB_PROJECT WANDB_ENTITY
fi

python -u evaluation/test.py \
  --model_dir "${MODEL_DIR}" \
  --use_best \
  --n_mols "${N_MOLS}" \
  --n_timesteps "${N_TIMESTEPS}" \
  --max_batch_size "${MAX_BATCH_SIZE}" \
  --seed "${SEED}" \
  --metrics \
  --output_file "${OUTPUT_FILE}" \
  "${EXTRA_ARGS[@]}"

echo "done=$(date)"
echo "metrics: ${OUT_DIR}/${OUT_STEM}_metrics.txt"
