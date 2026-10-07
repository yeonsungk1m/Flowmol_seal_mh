# Shared setup for the QM9 sbatch scripts; sourced, not submitted.
# Multi-GPU: one task per GPU, e.g. sbatch --gres=gpu:4 --ntasks-per-node=4 slurm/qm9/seal.sh
set -euo pipefail
# Slurm copies scripts into its spool directory; use the submission directory.
REPO_ROOT="${REPO_ROOT:-${SLURM_SUBMIT_DIR:-$(pwd)}}"
cd "$REPO_ROOT"

# Conda/MKL activation hooks may read unset environment variables.
set +u
source "${CONDA_SH:-/data9/dohoonkim/miniconda3/etc/profile.d/conda.sh}"
# Built by setup/build_env_pro6000.sh; ENV_NAME=<env> to use another.
conda activate "${ENV_NAME:-flowmol_bw}"
set -u
export PYTHONUNBUFFERED=1
export PYTHONPATH="$REPO_ROOT:$REPO_ROOT/tasknet${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-2}"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"
export WANDB_MODE="${WANDB_MODE:-offline}"
echo "FlowMol environment: $CONDA_PREFIX"
echo "Repository: $REPO_ROOT"

DEVICES="${SLURM_NTASKS_PER_NODE:-1}"
JOB_DIR="${JOB_DIR:-$REPO_ROOT/outputs/${SLURM_JOB_ID:-local-$(date +%Y%m%d-%H%M%S)}}"
LAUNCH=()
[[ -n "${SLURM_JOB_ID:-}" ]] && LAUNCH=(srun)

# train_qm9 CONFIG [train.py flags]: the run directory is created under $JOB_DIR.
train_qm9() {
  local config="$1"; shift
  "${LAUNCH[@]}" python -u train.py --config "$config" --devices "$DEVICES" \
    --output_dir "$JOB_DIR" "$@"
}

# evaluate_run RUN_DIR [evaluate_paper.py flags]: FlowMol3 paper metrics (% Valid,
# % PB-Valid, FG Dev., OOD Rings, GFN2-xTB dE_relax / RMSD) plus constraints on the
# val-best checkpoint (monitor: val_total_loss). Needs stats/ (not in git).
evaluate_run() {
  local run="$1"; shift
  local ckpt
  ckpt="$(python -m flowmol.model_utils.find_best_checkpoint "$run/checkpoints" | awk -F'\t' '/^BEST/ {print $3}')"
  echo "Evaluating $ckpt"
  python -u evaluation/evaluate_paper.py \
    --checkpoint "$ckpt" \
    --output "$run/evaluation_paper" \
    --stats "$REPO_ROOT/stats/seal_geometry_stats.pt" \
    --train-data "$REPO_ROOT/data/flowmol_qm9/train_data_processed.pt" \
    --reference-cache "$REPO_ROOT/stats/flowmol_qm9_paper_reference_v2.pt" \
    --count "${EVAL_COUNT:-5000}" --threads "${SLURM_CPUS_PER_TASK:-2}" "$@"
}

# train_then_evaluate CONFIG [train.py flags]; RUN_EVALUATION=0 skips evaluation.
train_then_evaluate() {
  train_qm9 "$@"
  if [[ "${RUN_EVALUATION:-1}" == "1" ]]; then
    for run in "$JOB_DIR"/*/; do
      evaluate_run "${run%/}"
    done
  fi
}
