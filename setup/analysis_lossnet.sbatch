#!/bin/bash
#SBATCH --job-name=fm3-lossnet
#SBATCH --partition=gpu
#SBATCH --qos=normal3
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=40G
#SBATCH --time=06:00:00
#SBATCH --exclude=master,n05
#SBATCH --output=/data7/yeonsungkim/Flowmol_seal_mh/slurm_output/fm3lossnet_%j.out
#SBATCH --error=/data7/yeonsungkim/Flowmol_seal_mh/slurm_output/fm3lossnet_%j.err
#
# Post-hoc loss-net ranking on graph-conditioned samples.
# Default: 500 test molecules, generator = epoch 6 best, loss nets = top-k epoch=*.ckpt.
#
# Optional env:
#   CHECKPOINT=runs/.../checkpoints/epoch=....ckpt
#   N_MOLS=500  N_TIMESTEPS=250  BATCH_SIZE=4  SEED=0

set -euo pipefail

REPO=/data7/yeonsungkim/Flowmol_seal_mh
cd "${REPO}"
export PATH="/data7/yeonsungkim/.conda/envs/flowmol_bw/bin:${PATH}"
export PYTHONUNBUFFERED=1
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
export MPLCONFIGDIR="/tmp/mpl_${USER}_${SLURM_JOB_ID:-local}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"

CHECKPOINT="${CHECKPOINT:-${REPO}/runs/runs_fm3/fm3_seal_single_reg_ll1e-4_ew1e-3_6lluffar/checkpoints/epoch=6-step=1143122.ckpt}"
N_MOLS="${N_MOLS:-500}"
N_TIMESTEPS="${N_TIMESTEPS:-250}"
BATCH_SIZE="${BATCH_SIZE:-4}"
SEED="${SEED:-0}"

echo "host=$(hostname) job=${SLURM_JOB_ID:-local} gpus=${CUDA_VISIBLE_DEVICES:-} start=$(date)"
echo "checkpoint=${CHECKPOINT} n_mols=${N_MOLS} timesteps=${N_TIMESTEPS} batch=${BATCH_SIZE} seed=${SEED}"

python lossnet_analysis.py ranking \
  --checkpoint "${CHECKPOINT}" \
  --n_mols "${N_MOLS}" \
  --n_timesteps "${N_TIMESTEPS}" \
  --batch_size "${BATCH_SIZE}" \
  --seed "${SEED}"

echo "done=$(date)"
