#!/bin/bash
#SBATCH --job-name=flowmol-qm9-seal
#SBATCH --gres=gpu:1
#SBATCH --ntasks-per-node=1
#SBATCH --time=48:00:00
#SBATCH --exclude=master,n01,n02
#SBATCH --mem=80GB
#SBATCH --cpus-per-task=2
#SBATCH --partition=gpu
#SBATCH --output=./logs/%A_out.log
#SBATCH --error=./logs/%A_error.log

# QM9 SEAL-dynamic, single head. Extra args go to train.py, e.g. --seal_backbone gvpgnn.
source "${SLURM_SUBMIT_DIR:-$(pwd)}/slurm/qm9/common.sh"
train_then_evaluate configs/qm9/seal.yml "$@"
