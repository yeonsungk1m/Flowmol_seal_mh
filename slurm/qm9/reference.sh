#!/bin/bash
#SBATCH --job-name=flowmol-qm9-reference
#SBATCH --time=48:00:00
#SBATCH --exclude=master,n01,n02
#SBATCH --mem=32GB
#SBATCH --cpus-per-task=2
#SBATCH --partition=gpu
#SBATCH --output=./logs/%A_out.log
#SBATCH --error=./logs/%A_error.log

# Same paper metrics and constraints as trained models, on every molecule of a
# QM9 split (SPLIT=train by default, or val/test); set EVAL_COUNT for a random
# subset instead. CPU only.
source "${SLURM_SUBMIT_DIR:-$(pwd)}/slurm/qm9/common.sh"
SPLIT="${SPLIT:-train}"
OUTPUT_DIR="${OUTPUT_DIR:-$REPO_ROOT/outputs/qm9_${SPLIT}}"
python -u evaluation/evaluate_paper.py \
  --dataset "$REPO_ROOT/data/flowmol_qm9/${SPLIT}_data_processed.pt" \
  --output "$OUTPUT_DIR" \
  --stats "$REPO_ROOT/stats/seal_geometry_stats.pt" \
  --train-data "$REPO_ROOT/data/flowmol_qm9/train_data_processed.pt" \
  --reference-cache "$REPO_ROOT/stats/flowmol_qm9_paper_reference_v2.pt" \
  ${EVAL_COUNT:+--count "$EVAL_COUNT"} --threads "${SLURM_CPUS_PER_TASK:-2}" "$@"
