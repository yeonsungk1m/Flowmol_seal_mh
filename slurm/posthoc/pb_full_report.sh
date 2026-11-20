#!/usr/bin/env bash
#SBATCH --job-name=pb-full-report
#SBATCH --nodelist=master
#SBATCH --ntasks-per-node=1
#SBATCH --time=48:00:00
#SBATCH --mem=80GB
#SBATCH --cpus-per-task=2
#SBATCH --partition=gpu
#SBATCH --output=./logs/%A_%a_%x_out.log
#SBATCH --error=./logs/%A_%a_%x_error.log
# PoseBusters full report (raw values) on one run's rank-1 samples per array task, CPU only.
# Normally submitted by slurm/posthoc/submit_qm9_analysis.sh, which sets RUNS and --array.
#
#   RUNS="274919 281312" sbatch --array=0-1 slurm/posthoc/pb_full_report.sh
#
# Output: outputs/<array job id>/pb_full_<run>.csv (one row per molecule)

set -euo pipefail
: "${SLURM_JOB_ID:?}"
: "${SLURM_SUBMIT_DIR:?}"

cd "$SLURM_SUBMIT_DIR"

source /data9/dohoonkim/miniconda3/etc/profile.d/conda.sh
conda activate "${ENV_NAME:-flowmol_bw}"
export PYTHONPATH="$PWD:$PWD/tasknet${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}"

read -r -a RUN_LIST <<< "${RUNS:?RUNS must list training job ids}"
RUN="${RUN_LIST[${SLURM_ARRAY_TASK_ID:?run as an array job}]}"
OUT_DIR="outputs/${SLURM_ARRAY_JOB_ID}"
mkdir -p "${OUT_DIR}"

echo "# run ${RUN} -> ${OUT_DIR}/pb_full_${RUN}.csv (host=$(hostname) start=$(date))"
python -u evaluation/posthoc/pb_full_report.py --run "${RUN}" --out "${OUT_DIR}/pb_full_${RUN}.csv"
echo "done=$(date)"
