#!/usr/bin/env bash
# Submit clash-only SEAL on QM9 (20 epochs): one multihead head [clash], shared trunk,
# regression, constant weight, negatives interpolation:2,noise:2 (same setting as 283952).
# Usage: bash slurm/qm9/train_clash.sh            # seed 42
#        SEED=1 bash slurm/qm9/train_clash.sh
# Preview: DRY_RUN=1 bash slurm/qm9/train_clash.sh
set -euo pipefail

REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${REPO_ROOT}"

# This is a submission helper, not a batch script.
if [[ -n "${SLURM_JOB_ID:-}" ]]; then
  echo "Run with bash slurm/qm9/train_clash.sh from the login node, not sbatch." >&2
  exit 1
fi

export SEED="${SEED:-42}" TRAIN_MODE=regression TOPK=3
export CONF_MODE=off MH_TRUNK=shared EW=1e-3
export RUN_NAME="qm9_flowmol_seal_clash_seed${SEED}"

cmd=(
  sbatch --job-name=qm9-flowmol-seal_clash --exclude=master,n01,n02
  slurm/qm9/train.sh flowmol/mh_const
  --set
  'mol_fm.seal_config.multihead_head_order=[clash]'
  'mol_fm.seal_config.multihead_pose_head_weights=[1.0]'
  'mol_fm.seal_config.multihead_head_loss_weights=[1.0]'
  'mol_fm.seal_config.margin_negative_modes=interpolation:2,noise:2'
)

if [[ "${DRY_RUN:-0}" == 1 ]]; then
  printf '%s\n' "SEED=${SEED} TRAIN_MODE=${TRAIN_MODE} TOPK=${TOPK} CONF_MODE=${CONF_MODE} MH_TRUNK=${MH_TRUNK} EW=${EW} RUN_NAME=${RUN_NAME}"
  printf '%q ' "${cmd[@]}"
  printf '\n'
else
  mkdir -p logs
  "${cmd[@]}"
fi
