#!/bin/bash
# Train FlowMol baseline (no SEAL loss-net) on 4 GPUs.
#
# Usage:
#   bash slurm/train_baseline_4gpu.sh
#   CUDA_VISIBLE_DEVICES=0,1,2,3 bash slurm/train_baseline_4gpu.sh
#   NAME=my_run bash slurm/train_baseline_4gpu.sh
#   NO_LOGGING=1 bash slurm/train_baseline_4gpu.sh
#   WANDB_ENTITY=your-entity bash slurm/train_baseline_4gpu.sh

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"
# shellcheck source=/dev/null
source "${REPO_ROOT}/setup/common_env.sh"
activate_flowmol_env
setup_wandb_env

CONFIG="${CONFIG:-configs/flowmol3.yml}"
NAME="${NAME:-fm3_baseline_4gpu}"
SEED="${SEED:-42}"
# Resume from a prior run directory or checkpoint (mutually exclusive with --config)
RESUME="${RESUME:-}"
# flowmol3.yml trainer_args.devices is already 4
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
export CUDA_VISIBLE_DEVICES

NO_LOGGING="${NO_LOGGING:-0}"

echo "=============================================="
echo " FlowMol baseline training (4 GPU)"
if [[ -n "${RESUME}" ]]; then
  echo " resume : ${RESUME}"
else
  echo " config : ${CONFIG}"
  echo " name   : ${NAME}"
fi
echo " GPUs   : ${CUDA_VISIBLE_DEVICES}"
if [[ "${NO_LOGGING}" == "1" ]]; then
  echo " wandb  : disabled"
else
  echo " wandb  : entity=${WANDB_ENTITY:-<default>} project=${WANDB_PROJECT} mode=${WANDB_MODE}"
fi
echo "=============================================="

EXTRA_ARGS=()
# train.py reads WANDB_* from the environment (not CLI flags)
if [[ "${NO_LOGGING}" == "1" ]]; then
  export WANDB_MODE=disabled
fi

if [[ -n "${RESUME}" ]]; then
  python -u train.py \
    --resume "${RESUME}" \
    --seed "${SEED}" \
    "${EXTRA_ARGS[@]}"
else
  python -u train.py \
    --config "${CONFIG}" \
    --name "${NAME}" \
    --seed "${SEED}" \
    --seal_type baseline \
    "${EXTRA_ARGS[@]}"
fi
