#!/bin/bash
#SBATCH --job-name=fm3-gbi-sweep
#SBATCH --gres=gpu:1
#SBATCH --ntasks-per-node=1
#SBATCH --time=48:00:00
#SBATCH --exclude=master,n01,n02
#SBATCH --mem=80GB
#SBATCH --cpus-per-task=4
#SBATCH --partition=gpu
#SBATCH --output=./logs/%A_%x_out.log
#SBATCH --error=./logs/%A_%x_error.log
#
# GPU part of a GBI hyperparameter sweep (gbi_eval.py sweep). Score afterwards with
# slurm/posthoc/gbi_sweep_metrics.sh on the same OUT_DIR.
#
# Required env:
#   MODE=pos|weight  CHECKPOINT=...ckpt  OUT_DIR=...
# Optional env:
#   N_MOLS=128  SEED=0  SWEEP_ARGS="--eps_list 1,10 --iters_list 5,20"
#   LOSS_CHECKPOINT=...ckpt  (loss_net weights from another checkpoint)

set -euo pipefail
: "${SLURM_JOB_ID:?}"
: "${SLURM_SUBMIT_DIR:?}"

cd "$SLURM_SUBMIT_DIR"

source /data9/dohoonkim/miniconda3/etc/profile.d/conda.sh
conda activate "${ENV_NAME:-flowmol_bw}"
export PYTHONPATH="$PWD:$PWD/tasknet${PYTHONPATH:+:$PYTHONPATH}"
REPO="$SLURM_SUBMIT_DIR"
export PYTHONUNBUFFERED=1
export MPLCONFIGDIR="/tmp/mpl_${USER}_${SLURM_JOB_ID:-local}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"

: "${MODE:?MODE is required (pos|weight)}"
: "${CHECKPOINT:?CHECKPOINT is required}"
: "${OUT_DIR:?OUT_DIR is required}"
N_MOLS="${N_MOLS:-128}"
SEED="${SEED:-0}"
SWEEP_ARGS="${SWEEP_ARGS:-}"
LOSS_ARGS=()
if [[ -n "${LOSS_CHECKPOINT:-}" ]]; then
  LOSS_ARGS=(--loss_checkpoint "${LOSS_CHECKPOINT}")
fi

echo "host=$(hostname) job=${SLURM_JOB_ID:-local} start=$(date)"
echo "mode=${MODE} checkpoint=${CHECKPOINT} loss_checkpoint=${LOSS_CHECKPOINT:-same} out_dir=${OUT_DIR} n_mols=${N_MOLS} seed=${SEED}"
echo "sweep_args=${SWEEP_ARGS}"

# shellcheck disable=SC2086
python -u evaluation/gbi_eval.py sweep \
  --mode "${MODE}" \
  --checkpoint "${CHECKPOINT}" \
  "${LOSS_ARGS[@]}" \
  --out_dir "${OUT_DIR}" \
  --n_mols "${N_MOLS}" \
  --seed "${SEED}" \
  ${SWEEP_ARGS}

echo "done=$(date)"
