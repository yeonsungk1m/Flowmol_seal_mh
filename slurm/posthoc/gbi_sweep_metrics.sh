#!/bin/bash
#SBATCH --job-name=cpu-gbi-sweep-metrics
#SBATCH --nodelist=master
#SBATCH --ntasks-per-node=1
#SBATCH --time=48:00:00
#SBATCH --mem=80GB
#SBATCH --cpus-per-task=8
#SBATCH --partition=gpu
#SBATCH --output=./logs/%A_%x_out.log
#SBATCH --error=./logs/%A_%x_error.log
#
# CPU only. Score a sweep directory from slurm/posthoc/gbi_sweep.sh (gbi_eval.py score).
# Result: ${OUT_DIR}/sweep_metrics.txt
#
# Required env:
#   OUT_DIR=...

set -euo pipefail
: "${SLURM_JOB_ID:?}"
: "${SLURM_SUBMIT_DIR:?}"

cd "$SLURM_SUBMIT_DIR"

source /data9/dohoonkim/miniconda3/etc/profile.d/conda.sh
conda activate "${ENV_NAME:-flowmol_bw}"
export PYTHONPATH="$PWD:$PWD/tasknet${PYTHONPATH:+:$PYTHONPATH}"
REPO="$SLURM_SUBMIT_DIR"
export PYTHONUNBUFFERED=1
export CUDA_VISIBLE_DEVICES=""
export MPLCONFIGDIR="/tmp/mpl_${USER}_${SLURM_JOB_ID:-local}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1

: "${OUT_DIR:?OUT_DIR is required}"

echo "host=$(hostname) job=${SLURM_JOB_ID:-local} start=$(date) out_dir=${OUT_DIR}"
python -u evaluation/gbi_eval.py score "${OUT_DIR}" --pb_workers "${SLURM_CPUS_PER_TASK:-16}"
echo "done=$(date)"
