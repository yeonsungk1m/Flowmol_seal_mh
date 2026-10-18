#!/bin/bash
# Evaluate a checkpoint on GPU with paper-style distribution metrics.
#
# Usage:
#   MODEL_DIR=runs/runs_fm3/fm3_baseline_4gpu_bdym62hw bash slurm/eval_gpu.sh
#   MODEL_DIR=... CHECKPOINT=.../epoch=18-step=....ckpt OUT_STEM=val_topk2_5k bash slurm/eval_gpu.sh
#   MODEL_DIR=... N_MOLS=5000 N_SUBSETS=5 bash slurm/eval_gpu.sh
#
# If CHECKPOINT is unset, uses val-best (--use_best).

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"
# shellcheck source=/dev/null
source "${REPO_ROOT}/setup/common_env.sh"
activate_flowmol_env
setup_wandb_env

MODEL_DIR="${MODEL_DIR:?MODEL_DIR is required}"
CHECKPOINT="${CHECKPOINT:-}"
N_MOLS="${N_MOLS:-5000}"
N_TIMESTEPS="${N_TIMESTEPS:-250}"
MAX_BATCH_SIZE="${MAX_BATCH_SIZE:-64}"
N_SUBSETS="${N_SUBSETS:-5}"
SEED="${SEED:-42}"
NO_LOGGING="${NO_LOGGING:-0}"
WANDB_PREFIX="${WANDB_PREFIX:-dist_geom_eval}"
ENERGY_DIV="${ENERGY_DIV:-1}"
REOS_RAW="${REOS_RAW:-1}"
SKIP_IF_DONE="${SKIP_IF_DONE:-1}"

export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-${SLURM_CPUS_PER_TASK:-8}}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export NUMEXPR_NUM_THREADS="${NUMEXPR_NUM_THREADS:-1}"

OUT_DIR="${OUT_DIR:-${MODEL_DIR}/samples}"
OUT_STEM="${OUT_STEM:-val_best_5k}"
OUTPUT_FILE="${OUTPUT_FILE:-${OUT_DIR}/${OUT_STEM}.sdf}"
mkdir -p "${OUT_DIR}"

METRICS_TXT="${OUT_DIR}/${OUT_STEM}_metrics.txt"
if [[ "${SKIP_IF_DONE}" == "1" && -f "${METRICS_TXT}" && -f "${OUTPUT_FILE}" ]]; then
  echo "SKIP: existing metrics ${METRICS_TXT}"
  exit 0
fi

# Ensure MMFF energy reference exists for energy_js_div
ENERGY_DIST="${ENERGY_DIST:-data/geom_full_kekulized/energy_dist.npz}"
if [[ "${ENERGY_DIV}" == "1" && ! -f "${ENERGY_DIST}" ]]; then
  echo "energy_dist.npz missing; building (${ENERGY_DIST})"
  python -u evaluation/build_energy_dist.py \
    --config configs/flowmol3.yml \
    --n_mols "${ENERGY_DIST_N_MOLS:-50000}" \
    --output "${ENERGY_DIST}"
fi

echo "=============================================="
echo " FlowMol GPU eval (dist metrics)"
echo " model_dir : ${MODEL_DIR}"
if [[ -n "${CHECKPOINT}" ]]; then
  echo " checkpoint: ${CHECKPOINT}"
else
  echo " checkpoint: val-best (--use_best)"
fi
echo " n_mols    : ${N_MOLS}"
echo " timesteps : ${N_TIMESTEPS}"
echo " batch     : ${MAX_BATCH_SIZE}"
echo " subsets   : ${N_SUBSETS}"
echo " energy_div: ${ENERGY_DIV}"
echo " reos_raw  : ${REOS_RAW}"
echo " out_stem  : ${OUT_STEM}"
echo " output    : ${OUTPUT_FILE}"
echo " cuda_vis  : ${CUDA_VISIBLE_DEVICES:-<unset>}"
echo "=============================================="

python -u -m flowmol.model_utils.find_best_checkpoint "${MODEL_DIR}/checkpoints" --list > "${OUT_DIR}/${OUT_STEM}_candidates.txt"
head -10 "${OUT_DIR}/${OUT_STEM}_candidates.txt" || true

EXTRA_ARGS=(--metrics --n_subsets "${N_SUBSETS}")
if [[ "${ENERGY_DIV}" == "1" ]]; then
  EXTRA_ARGS+=(--energy_div)
fi
if [[ "${REOS_RAW}" == "1" ]]; then
  EXTRA_ARGS+=(--reos_raw)
fi
if [[ "${NO_LOGGING}" != "1" ]]; then
  EXTRA_ARGS+=(--wandb --wandb_prefix "${WANDB_PREFIX}")
  export WANDB_MODE WANDB_PROJECT WANDB_ENTITY
fi

CKPT_ARGS=()
if [[ -n "${CHECKPOINT}" ]]; then
  CKPT_ARGS=(--checkpoint "${CHECKPOINT}")
else
  CKPT_ARGS=(--model_dir "${MODEL_DIR}" --use_best)
fi

python -u evaluation/test.py \
  "${CKPT_ARGS[@]}" \
  --n_mols "${N_MOLS}" \
  --n_timesteps "${N_TIMESTEPS}" \
  --max_batch_size "${MAX_BATCH_SIZE}" \
  --seed "${SEED}" \
  --output_file "${OUTPUT_FILE}" \
  "${EXTRA_ARGS[@]}"

echo "done=$(date)"
echo "metrics: ${METRICS_TXT}"
