#!/bin/bash
# Train FlowMol with SEAL-dynamic loss-net on 4 GPUs.
#
# Usage:
#   bash train_dynamic_4gpu.sh
#   CUDA_VISIBLE_DEVICES=0,1,2,3 bash train_dynamic_4gpu.sh
#   NAME=my_run BACKBONE=gvpgnn HEAD_MODE=multi bash slurm/train_dynamic_4gpu.sh
#   NO_LOGGING=1 bash train_dynamic_4gpu.sh
#   WANDB_ENTITY=your-entity bash train_dynamic_4gpu.sh

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"
# shellcheck source=/dev/null
source "${REPO_ROOT}/setup/common_env.sh"
activate_flowmol_env
setup_wandb_env

CONFIG="${CONFIG:-configs/flowmol3.yml}"
NAME="${NAME:-fm3_seal_dynamic_4gpu}"
SEED="${SEED:-42}"
# Resume from a prior run directory or checkpoint (mutually exclusive with --config)
RESUME="${RESUME:-}"
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
export CUDA_VISIBLE_DEVICES
# For 2+2 packing on one 4-GPU node: DEVICES=2 MAX_EDGES=100000
DEVICES="${DEVICES:-}"
MAX_EDGES="${MAX_EDGES:-}"

NO_LOGGING="${NO_LOGGING:-0}"

# SEAL knobs (override via env)
BACKBONE="${BACKBONE:-graphormer}"       # linear | gvpgnn | graphormer
HEAD_MODE="${HEAD_MODE:-single}"         # single | multi
CONDITION_ON_INPUT="${CONDITION_ON_INPUT:-true}"
CANDIDATE_CATEGORIES="${CANDIDATE_CATEGORIES:-pred}"  # pred | gold
ENERGY_WEIGHT="${ENERGY_WEIGHT:-1e-3}"
LR_LOSS="${LR_LOSS:-1e-4}"
MARGIN_RATIO="${MARGIN_RATIO:-1.0}"
MARGIN_DELTA_MODE="${MARGIN_DELTA_MODE:-rmse}"
MARGIN_ALPHA="${MARGIN_ALPHA:-1.0}"
TRAIN_MODE="${TRAIN_MODE:-margin}"                 # margin | regression
MARGIN_BASE_MODE="${MARGIN_BASE_MODE:-hinge}"      # hinge | cali (margin only)
MARGIN_CALI_BETA="${MARGIN_CALI_BETA:-1.0}"
FF_BETA="${FF_BETA:-0.0}"
FF_WARMUP_EPOCHS="${FF_WARMUP_EPOCHS:-1.0}"
FF_FAIL_RATE_DISABLE="${FF_FAIL_RATE_DISABLE:-0.5}"

echo "=============================================="
echo " FlowMol SEAL-dynamic training"
if [[ -n "${RESUME}" ]]; then
  echo " resume        : ${RESUME}"
else
  echo " config        : ${CONFIG}"
  echo " name          : ${NAME}"
  echo " backbone      : ${BACKBONE}"
  echo " head_mode     : ${HEAD_MODE}"
  echo " condition     : ${CONDITION_ON_INPUT}"
  echo " candidates    : ${CANDIDATE_CATEGORIES}"
  echo " energy_weight : ${ENERGY_WEIGHT}"
  echo " lr_loss       : ${LR_LOSS}"
  echo " margin_delta  : ${MARGIN_DELTA_MODE}"
  echo " margin_alpha  : ${MARGIN_ALPHA}"
  echo " train_mode    : ${TRAIN_MODE}"
  echo " base_mode     : ${MARGIN_BASE_MODE}"
  echo " cali_beta     : ${MARGIN_CALI_BETA}"
  echo " ff_beta       : ${FF_BETA}"
  echo " ff_warmup     : ${FF_WARMUP_EPOCHS}"
fi
echo " GPUs          : ${CUDA_VISIBLE_DEVICES}"
[[ -n "${DEVICES}" ]] && echo " devices       : ${DEVICES}"
[[ -n "${MAX_EDGES}" ]] && echo " max_edges     : ${MAX_EDGES}"
if [[ "${NO_LOGGING}" == "1" ]]; then
  echo " wandb         : disabled"
else
  echo " wandb         : entity=${WANDB_ENTITY:-<default>} project=${WANDB_PROJECT} mode=${WANDB_MODE}"
fi
echo "=============================================="

EXTRA_ARGS=()
# train.py reads WANDB_* from the environment (not CLI flags)
if [[ "${NO_LOGGING}" == "1" ]]; then
  export WANDB_MODE=disabled
fi
if [[ -n "${DEVICES}" ]]; then
  EXTRA_ARGS+=(--devices "${DEVICES}")
fi
if [[ -n "${MAX_EDGES}" ]]; then
  EXTRA_ARGS+=(--max_edges "${MAX_EDGES}")
fi

if [[ -n "${RESUME}" ]]; then
  python train.py \
    --resume "${RESUME}" \
    --seed "${SEED}" \
    "${EXTRA_ARGS[@]}"
else
  python train.py \
    --config "${CONFIG}" \
    --name "${NAME}" \
    --seed "${SEED}" \
    --seal_type dynamic \
    --seal_backbone "${BACKBONE}" \
    --seal_head_mode "${HEAD_MODE}" \
    --seal_condition_on_input "${CONDITION_ON_INPUT}" \
    --seal_candidate_categories "${CANDIDATE_CATEGORIES}" \
    --seal_energy_weight "${ENERGY_WEIGHT}" \
    --seal_lr_loss "${LR_LOSS}" \
    --seal_margin_ratio "${MARGIN_RATIO}" \
    --seal_margin_delta_mode "${MARGIN_DELTA_MODE}" \
    --seal_margin_alpha "${MARGIN_ALPHA}" \
    --seal_train_mode "${TRAIN_MODE}" \
    --seal_margin_base_mode "${MARGIN_BASE_MODE}" \
    --seal_margin_cali_beta "${MARGIN_CALI_BETA}" \
    --seal_ff_beta "${FF_BETA}" \
    --seal_ff_warmup_epochs "${FF_WARMUP_EPOCHS}" \
    --seal_ff_fail_rate_disable "${FF_FAIL_RATE_DISABLE}" \
    "${EXTRA_ARGS[@]}"
fi
