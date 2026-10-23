#!/usr/bin/env bash
# Raw or EMA-normalized log-sum-exp margin; one GPU. LSE_NORMALIZATION=ema selects EMA.
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"
source setup/common_env.sh
activate_flowmol_env
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export WANDB_MODE="${WANDB_MODE:-offline}"
case "${LSE_NORMALIZATION:-none}" in
  none) CONFIG=configs/experiments/qm9/flowmol/seal_single_logsumexp.yaml ;;
  ema) CONFIG=configs/experiments/qm9/flowmol/seal_single_logsumexp_ema.yaml ;;
  *) echo 'LSE_NORMALIZATION must be none or ema' >&2; exit 2 ;;
esac
exec python -u train.py --config "${CONFIG}" \
  --seed "${SEED:-42}" "$@"
