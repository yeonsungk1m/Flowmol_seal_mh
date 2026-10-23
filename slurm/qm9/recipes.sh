#!/usr/bin/env bash
#SBATCH --job-name=flowmol-qm9-recipe
#SBATCH --gres=gpu:1
#SBATCH --ntasks-per-node=1
#SBATCH --time=48:00:00
#SBATCH --exclude=master,n01,n02
#SBATCH --mem=80GB
#SBATCH --cpus-per-task=2
#SBATCH --partition=gpu
#SBATCH --output=./logs/%A_%x_out.log
#SBATCH --error=./logs/%A_%x_error.log
# QM9 training recipes. Under sbatch the chosen recipe runs (RUN defaults to 1):
#   sbatch slurm/qm9/recipes.sh mh_branched
#
# Data (once):
#   mkdir -p data/qm9_raw && cd data/qm9_raw
#   wget https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/molnet_publish/qm9.zip
#   unzip qm9.zip && rm qm9.zip
#   wget https://ndownloader.figshare.com/files/3195404 -O uncharacterized.txt
#   cd ../..
#   python utils/process_qm9.py --config="${CONFIG}"
#
# Rates used on GEOM SEAL (keep these unless you are sweeping):
#   lr  = 1e-4   flow / task optimizer  (yaml lr_scheduler.base_lr, or --lr)
#   ll  = 1e-4   loss-net optimizer     (--seal_lr_loss)
#   ew  = 1e-3   energy weight on the flow update  (--seal_energy_weight)
#   train_mode = regression
#
# Print every command:
#   bash slurm/qm9/recipes.sh
# Print one:
#   bash slurm/qm9/recipes.sh mh_branched
# Run one locally:
#   RUN=1 bash slurm/qm9/recipes.sh baseline

set -euo pipefail

if [[ -n "${SLURM_JOB_ID:-}" ]]; then
  # Slurm copies scripts into its spool directory; use the submission directory.
  cd "${SLURM_SUBMIT_DIR}"
  source /data9/dohoonkim/miniconda3/etc/profile.d/conda.sh
  conda activate "${ENV_NAME:-flowmol_bw}"
  export PYTHONPATH="$PWD:$PWD/tasknet${PYTHONPATH:+:$PYTHONPATH}"
  export PYTHONUNBUFFERED=1
  RUN="${RUN:-1}"
fi

CONFIG="${CONFIG:-configs/qm9_ctmc.yaml}"
SEED="${SEED:-42}"
LR="${LR:-1e-4}"
LL="${LL:-1e-4}"
EW="${EW:-1e-3}"
TRAIN_MODE="${TRAIN_MODE:-regression}"
PYTHON="${PYTHON:-python}"
RUN="${RUN:-0}"

common_seal=(
  --config "${CONFIG}"
  --seed "${SEED}"
  --lr "${LR}"
  --seal_type dynamic
  --seal_architecture gvpgnn
  --seal_input_mode coords_plus_gt_ace
  --seal_topology complete
  --seal_train_mode "${TRAIN_MODE}"
  --seal_energy_weight "${EW}"
  --seal_lr_loss "${LL}"
)

cmd_baseline() {
  echo "${PYTHON}" -u train.py \
    --config "${CONFIG}" \
    --name qm9_baseline \
    --seed "${SEED}" \
    --lr "${LR}" \
    --seal_type baseline
}

cmd_seal_scalar() {
  echo "${PYTHON}" -u train.py \
    "${common_seal[@]}" \
    --name "qm9_seal_scalar_reg_ll${LL}_ew${EW}" \
    --seal_loss_head_mode scalar
}

cmd_mh_shared() {
  echo "${PYTHON}" -u train.py \
    "${common_seal[@]}" \
    --name "qm9_seal_mh_shared_reg_ll${LL}_ew${EW}" \
    --seal_loss_head_mode multihead \
    --seal_trunk_mode shared
}

cmd_mh_branched() {
  echo "${PYTHON}" -u train.py \
    "${common_seal[@]}" \
    --name "qm9_seal_mh_branched_reg_ll${LL}_ew${EW}" \
    --seal_loss_head_mode multihead \
    --seal_trunk_mode branched
}

cmd_mh_independent() {
  echo "${PYTHON}" -u train.py \
    "${common_seal[@]}" \
    --name "qm9_seal_mh_independent_reg_ll${LL}_ew${EW}" \
    --seal_loss_head_mode multihead \
    --seal_trunk_mode independent
}

print_or_run() {
  local title="$1"
  shift
  echo
  echo "# ${title}"
  # shellcheck disable=SC2048
  local cmdline
  cmdline="$("$@")"
  echo "${cmdline}"
  if [[ "${RUN}" == "1" ]]; then
    eval "${cmdline}"
  fi
}

case "${1:-all}" in
  all)
    print_or_run "1. baseline (no loss-net)" cmd_baseline
    print_or_run "2. SEAL scalar (not multi-head)" cmd_seal_scalar
    print_or_run "3a. SEAL multi-head, gvpgnn shared" cmd_mh_shared
    print_or_run "3b. SEAL multi-head, gvpgnn branched (default branch_depth=2, branch_scalar_size=64)" cmd_mh_branched
    print_or_run "3c. SEAL multi-head, gvpgnn independent" cmd_mh_independent
    echo
    echo "# branched defaults come from code: branch_depth=2, branch_scalar_size=64."
    echo "# Override with --seal_branch_depth / --seal_branch_scalar_size if needed."
    ;;
  baseline) print_or_run "baseline" cmd_baseline ;;
  seal_scalar) print_or_run "SEAL scalar" cmd_seal_scalar ;;
  mh_shared) print_or_run "SEAL multi-head shared" cmd_mh_shared ;;
  mh_branched) print_or_run "SEAL multi-head branched" cmd_mh_branched ;;
  mh_independent) print_or_run "SEAL multi-head independent" cmd_mh_independent ;;
  *)
    echo "unknown recipe: $1" >&2
    echo "use: all | baseline | seal_scalar | mh_shared | mh_branched | mh_independent" >&2
    exit 1
    ;;
esac
