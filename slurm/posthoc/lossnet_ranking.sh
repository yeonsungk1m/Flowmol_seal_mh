#!/bin/bash
#SBATCH --job-name=fm3-lossnet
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
# Post-hoc loss-net ranking on graph-conditioned samples.
# Default: 500 test molecules, generator = epoch 6 best, loss nets = top-k epoch=*.ckpt.
#
# Optional env:
#   CHECKPOINT=runs/.../checkpoints/epoch=....ckpt
#   N_MOLS=500  N_TIMESTEPS=250  BATCH_SIZE=4  SEED=0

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

CHECKPOINT="${CHECKPOINT:-${REPO}/runs/runs_fm3/fm3_seal_single_reg_ll1e-4_ew1e-3_6lluffar/checkpoints/epoch=6-step=1143122.ckpt}"
N_MOLS="${N_MOLS:-500}"
N_TIMESTEPS="${N_TIMESTEPS:-250}"
BATCH_SIZE="${BATCH_SIZE:-4}"
SEED="${SEED:-0}"

echo "host=$(hostname) job=${SLURM_JOB_ID:-local} gpus=${CUDA_VISIBLE_DEVICES:-} start=$(date)"
echo "checkpoint=${CHECKPOINT} n_mols=${N_MOLS} timesteps=${N_TIMESTEPS} batch=${BATCH_SIZE} seed=${SEED}"

python -u evaluation/lossnet_analysis.py ranking \
  --checkpoint "${CHECKPOINT}" \
  --n_mols "${N_MOLS}" \
  --n_timesteps "${N_TIMESTEPS}" \
  --batch_size "${BATCH_SIZE}" \
  --seed "${SEED}"

echo "done=$(date)"
