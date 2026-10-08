#!/bin/bash
#SBATCH --job-name=fm3-gbi-sweep
#SBATCH --partition=gpu
#SBATCH --qos=normal3
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=40G
#SBATCH --time=6:00:00
#SBATCH --exclude=master,n05
#SBATCH --output=/data7/yeonsungkim/Flowmol_seal_mh/slurm_output/fm3gbisweep_%j.out
#SBATCH --error=/data7/yeonsungkim/Flowmol_seal_mh/slurm_output/fm3gbisweep_%j.err
#
# GPU part of a GBI hyperparameter sweep (gbi_eval.py sweep). Score afterwards with
# gbi_sweep_metrics.sbatch on the same OUT_DIR.
#
# Required env:
#   MODE=pos|weight  CHECKPOINT=...ckpt  OUT_DIR=...
# Optional env:
#   N_MOLS=128  SEED=0  SWEEP_ARGS="--eps_list 1,10 --iters_list 5,20"
#   LOSS_CHECKPOINT=...ckpt  (loss_net weights from another checkpoint)

set -euo pipefail

REPO=/data7/yeonsungkim/Flowmol_seal_mh
cd "${REPO}"
export PATH="/data7/yeonsungkim/.conda/envs/flowmol_bw/bin:${PATH}"
export PYTHONUNBUFFERED=1
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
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
python gbi_eval.py sweep \
  --mode "${MODE}" \
  --checkpoint "${CHECKPOINT}" \
  "${LOSS_ARGS[@]}" \
  --out_dir "${OUT_DIR}" \
  --n_mols "${N_MOLS}" \
  --seed "${SEED}" \
  ${SWEEP_ARGS}

echo "done=$(date)"
