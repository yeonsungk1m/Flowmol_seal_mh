#!/bin/bash
#SBATCH --job-name=fm3-gbi
#SBATCH --gres=gpu:1
#SBATCH --ntasks-per-node=1
#SBATCH --time=48:00:00
#SBATCH --exclude=master,n01,n02
#SBATCH --mem=80GB
#SBATCH --cpus-per-task=4
#SBATCH --partition=gpu
#SBATCH --output=./logs/%A_%x_out.log
#SBATCH --error=./logs/%A_%x_error.log
#
# One seed, one GPU: sample N_MOLS molecules, apply GBI, and save the same molecules
# before and after the update:
#   ${EVAL_DIR}/before/${SAVE_PREFIX}_rep${REP}_seed${SEED}.sdf
#   ${EVAL_DIR}/after/${SAVE_PREFIX}_rep${REP}_seed${SEED}.sdf
# Each directory has the layout eval_metrics_cpu.sbatch / eval_xtb_rmsd_*.sbatch expect.
# See slurm/posthoc/submit_gbi_eval.sh.
#
# Required env:
#   MODE=pos|weight               # pos: gbi_eval.py pos, weight: gbi_eval.py weight
#   CHECKPOINT=runs/.../checkpoints/epoch=...ckpt
#   EVAL_DIR=runs/.../samples/gbi_<name>
#   REP=0                         # seed = SEED_BASE + REP
# Optional env:
#   SEED_BASE=42  N_MOLS=1000  N_TIMESTEPS=250  SAVE_PREFIX=flowmol_eval_1k
#   BATCH_SIZE (pos: 64, weight: 12)
#   GBI_ARGS  extra flags for the GBI script
#             (pos default:    --num_iters 5 --eps 0.1)
#             (weight default: --train_scope last_layer --iter 2 --eta 1e-4 --alpha 1e-3 --grad_last_k 1)

set -euo pipefail
: "${SLURM_JOB_ID:?}"
: "${SLURM_SUBMIT_DIR:?}"

cd "$SLURM_SUBMIT_DIR"

source /data9/dohoonkim/miniconda3/etc/profile.d/conda.sh
conda activate "${ENV_NAME:-flowmol_bw}"
export PYTHONPATH="$PWD:$PWD/tasknet${PYTHONPATH:+:$PYTHONPATH}"
REPO="$SLURM_SUBMIT_DIR"
export PYTHONUNBUFFERED=1
export MPLCONFIGDIR="/tmp/mpl_${USER}_${SLURM_JOB_ID:-local}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"

: "${MODE:?MODE is required (pos|weight)}"
: "${CHECKPOINT:?CHECKPOINT is required}"
: "${EVAL_DIR:?EVAL_DIR is required}"
: "${REP:?REP is required}"
SEED_BASE="${SEED_BASE:-42}"
N_MOLS="${N_MOLS:-1000}"
N_TIMESTEPS="${N_TIMESTEPS:-250}"
SAVE_PREFIX="${SAVE_PREFIX:-flowmol_eval_1k}"

case "${MODE}" in
  pos)
    GBI_CMD=(evaluation/gbi_eval.py pos)
    BATCH_SIZE="${BATCH_SIZE:-64}"
    GBI_ARGS="${GBI_ARGS:---num_iters 5 --eps 0.1}"
    ;;
  weight)
    GBI_CMD=(evaluation/gbi_eval.py weight)
    BATCH_SIZE="${BATCH_SIZE:-12}"
    GBI_ARGS="${GBI_ARGS:---train_scope last_layer --iter 2 --eta 1e-4 --alpha 1e-3 --grad_last_k 1}"
    ;;
  *)
    echo "ERROR: MODE must be pos or weight, got ${MODE}" >&2
    exit 1
    ;;
esac

SEED=$((SEED_BASE + REP))
NAME="${SAVE_PREFIX}_rep${REP}_seed${SEED}"
BEFORE_SDF="${EVAL_DIR}/before/${NAME}.sdf"
AFTER_SDF="${EVAL_DIR}/after/${NAME}.sdf"
mkdir -p "${EVAL_DIR}/before" "${EVAL_DIR}/after"

echo "host=$(hostname) job=${SLURM_JOB_ID:-local} gpus=${CUDA_VISIBLE_DEVICES:-} start=$(date)"
echo "mode=${MODE} checkpoint=${CHECKPOINT}"
echo "rep=${REP} seed=${SEED} n_mols=${N_MOLS} timesteps=${N_TIMESTEPS} batch=${BATCH_SIZE}"
echo "gbi_args=${GBI_ARGS}"

if [[ -f "${BEFORE_SDF}" && -f "${AFTER_SDF}" ]]; then
  echo "skip: existing ${BEFORE_SDF} and ${AFTER_SDF}"
  exit 0
fi
for d in before after; do
  echo "${CHECKPOINT}" > "${EVAL_DIR}/${d}/checkpoint.txt"
done
echo "mode=${MODE} gbi_args=${GBI_ARGS} batch=${BATCH_SIZE} n_timesteps=${N_TIMESTEPS}" > "${EVAL_DIR}/gbi_config.txt"

# shellcheck disable=SC2086
python -u "${GBI_CMD[@]}" \
  --checkpoint "${CHECKPOINT}" \
  --n_mols "${N_MOLS}" \
  --batch_size "${BATCH_SIZE}" \
  --n_timesteps "${N_TIMESTEPS}" \
  --seed "${SEED}" \
  --device cuda \
  --before_sdf "${BEFORE_SDF}" \
  --after_sdf "${AFTER_SDF}" \
  --output_json "${EVAL_DIR}/gbi_energy_rep${REP}_seed${SEED}.json" \
  ${GBI_ARGS}

echo "done=$(date)"
