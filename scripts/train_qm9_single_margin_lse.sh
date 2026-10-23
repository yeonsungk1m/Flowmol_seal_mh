#!/usr/bin/env bash
# Raw log-sum-exp RMSE/bond/angle margin, DH settings, one GPU.
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"
source setup/common_env.sh
activate_flowmol_env
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export WANDB_MODE="${WANDB_MODE:-offline}"
exec python -u train.py --config configs/experiments/qm9/flowmol/seal_single_logsumexp.yaml \
  --seed "${SEED:-42}" "$@"
