#!/bin/bash
#SBATCH --job-name=flowmol-qm9-evaluate
#SBATCH --gres=gpu:1
#SBATCH --ntasks-per-node=1
#SBATCH --time=48:00:00
#SBATCH --exclude=master,n01,n02
#SBATCH --mem=80GB
#SBATCH --cpus-per-task=2
#SBATCH --partition=gpu
#SBATCH --output=./logs/%A_out.log
#SBATCH --error=./logs/%A_error.log

# Paper metrics for finished jobs:
#   sbatch slurm/qm9/evaluate.sh TRAIN_JOB_ID [TRAIN_JOB_ID ...] [evaluate_paper.py flags]
source "${SLURM_SUBMIT_DIR:-$(pwd)}/slurm/qm9/common.sh"
JOBS=()
while [[ $# -gt 0 && "$1" =~ ^[0-9]+$ ]]; do
  JOBS+=("$1")
  shift
done
if [[ ${#JOBS[@]} -eq 0 ]]; then
  echo "Usage: sbatch slurm/qm9/evaluate.sh TRAIN_JOB_ID [TRAIN_JOB_ID ...] [evaluation flags]" >&2
  exit 2
fi
for JOB in "${JOBS[@]}"; do
  for run in "$REPO_ROOT/outputs/$JOB"/*/; do
    evaluate_run "${run%/}" "$@"
  done
done
