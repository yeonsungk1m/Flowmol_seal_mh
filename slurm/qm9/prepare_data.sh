#!/bin/bash
#SBATCH --job-name=flowmol-qm9-prepare
#SBATCH --time=12:00:00
#SBATCH --exclude=master,n01,n02
#SBATCH --mem=32GB
#SBATCH --cpus-per-task=2
#SBATCH --partition=gpu
#SBATCH --output=./logs/%A_out.log
#SBATCH --error=./logs/%A_error.log

# Build data/flowmol_qm9 from the QM9 .smol splits (processed splits, marginals,
# atom-count histogram, train valency table). CPU only. Extra args go to
# utils/prepare_qm9_smol.py, e.g. --input /path/to/smol --output data/other_dir.
#   sbatch slurm/qm9/prepare_data.sh
# Add only train_data_valencies_kekulized.json to an existing data/flowmol_qm9:
#   VALENCIES_ONLY=1 sbatch slurm/qm9/prepare_data.sh
source "${SLURM_SUBMIT_DIR:-$(pwd)}/slurm/qm9/common.sh"
ARGS=()
[[ "${VALENCIES_ONLY:-0}" == "1" ]] && ARGS+=(--valencies-only)
python -u utils/prepare_qm9_smol.py "${ARGS[@]}" "$@"
