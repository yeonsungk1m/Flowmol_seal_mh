#!/usr/bin/env bash
#SBATCH --job-name=qm9-analysis-tables
#SBATCH --nodelist=master
#SBATCH --ntasks-per-node=1
#SBATCH --time=48:00:00
#SBATCH --mem=80GB
#SBATCH --cpus-per-task=1
#SBATCH --partition=gpu
#SBATCH --output=./logs/%A_%x_out.log
#SBATCH --error=./logs/%A_%x_error.log
# Build the QM9 analysis tables (evaluation/posthoc/qm9_analysis_tables.py), CPU only.
# Normally submitted by slurm/posthoc/submit_qm9_analysis.sh.
#
#   MODE=hedge RUNS="281312 281308" sbatch slurm/posthoc/qm9_analysis_tables.sh
#   MODE=pb RUNS="274919 281312" PB_DIR=outputs/<pb job id> sbatch slurm/posthoc/qm9_analysis_tables.sh
#
# Output: outputs/<job id>/config.yml, results_*.csv; the tables are also printed to the log.

set -euo pipefail
: "${SLURM_JOB_ID:?}"
: "${SLURM_SUBMIT_DIR:?}"

cd "$SLURM_SUBMIT_DIR"

source /data9/dohoonkim/miniconda3/etc/profile.d/conda.sh
conda activate "${ENV_NAME:-flowmol_bw}"
export PYTHONPATH="$PWD:$PWD/tasknet${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1

read -r -a RUN_LIST <<< "${RUNS:?RUNS must list training job ids}"
args=("${MODE:?MODE must be pb or hedge}" --runs "${RUN_LIST[@]}" --out_dir "outputs/${SLURM_JOB_ID}")
[[ -n "${PB_DIR:-}" ]] && args+=(--pb_dir "${PB_DIR}")

python -u evaluation/posthoc/qm9_analysis_tables.py "${args[@]}"
