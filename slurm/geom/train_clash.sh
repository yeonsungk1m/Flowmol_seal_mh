#!/usr/bin/env bash
# Submit clash-only SEAL on GEOM-Drugs for 10 epochs: one multihead head [clash], shared trunk,
# regression, constant weight, negatives interpolation:2,noise:2.
# Usage: bash slurm/geom/train_clash.sh
# Preview: DRY_RUN=1 bash slurm/geom/train_clash.sh
# 10 epochs may not fit in one 48 h job; continue with
#   RESUME=<jobid> sbatch slurm/geom/train.sh flowmol/mh_const
set -euo pipefail

REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${REPO_ROOT}"

# This is a submission helper, not a batch script.
if [[ -n "${SLURM_JOB_ID:-}" ]]; then
  echo "Run with bash slurm/geom/train_clash.sh from the login node, not sbatch." >&2
  exit 1
fi
if [[ -n "${RESUME:-}" ]]; then
  echo "For a new clash-only run, unset RESUME. Resume existing runs through slurm/geom/train.sh." >&2
  exit 1
fi

export SEED=42 EPOCHS=10 TRAIN_MODE=regression TOPK=3
export CONF_MODE=off MH_TRUNK=shared EW=1e-3
export RUN_NAME=geom_flowmol_seal_clash

# GPUs (4), time (48 h), memory and nodes come from train.sh's #SBATCH lines.
cmd=(
  sbatch --job-name=geom-flowmol-seal_clash
  slurm/geom/train.sh flowmol/mh_const
  --set
  'mol_fm.seal_config.multihead_head_order=[clash]'
  'mol_fm.seal_config.multihead_pose_head_weights=[1.0]'
  'mol_fm.seal_config.multihead_head_loss_weights=[1.0]'
  'mol_fm.seal_config.margin_negative_modes=interpolation:2,noise:2'
)

if [[ "${DRY_RUN:-0}" == 1 ]]; then
  printf '%s\n' "SEED=${SEED} EPOCHS=${EPOCHS} TRAIN_MODE=${TRAIN_MODE} TOPK=${TOPK} CONF_MODE=${CONF_MODE} MH_TRUNK=${MH_TRUNK} EW=${EW} RUN_NAME=${RUN_NAME}"
  printf '%q ' "${cmd[@]}"
  printf '\n'
else
  mkdir -p logs
  "${cmd[@]}"
fi
