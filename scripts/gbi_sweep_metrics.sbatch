#!/bin/bash
#SBATCH --job-name=cpu-gbi-sweep-metrics
#SBATCH --partition=gpu
#SBATCH --qos=6gpu200mem
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=4:00:00
#SBATCH --exclude=master
#SBATCH --output=/data7/yeonsungkim/Flowmol_seal_mh/slurm_output/fm3gbisweepm_%j.out
#SBATCH --error=/data7/yeonsungkim/Flowmol_seal_mh/slurm_output/fm3gbisweepm_%j.err
#
# CPU only. Score a sweep directory from gbi_sweep.sbatch (gbi_eval.py score).
# Result: ${OUT_DIR}/sweep_metrics.txt
#
# Required env:
#   OUT_DIR=...

set -euo pipefail

REPO=/data7/yeonsungkim/Flowmol_seal_mh
cd "${REPO}"
export PATH="/data7/yeonsungkim/.conda/envs/flowmol/bin:${PATH}"
export PYTHONUNBUFFERED=1
export CUDA_VISIBLE_DEVICES=""
export MPLCONFIGDIR="/tmp/mpl_${USER}_${SLURM_JOB_ID:-local}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1

: "${OUT_DIR:?OUT_DIR is required}"

echo "host=$(hostname) job=${SLURM_JOB_ID:-local} start=$(date) out_dir=${OUT_DIR}"
python gbi_eval.py score "${OUT_DIR}" --pb_workers "${SLURM_CPUS_PER_TASK:-16}"
echo "done=$(date)"
