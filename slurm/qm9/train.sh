#!/usr/bin/env bash
#SBATCH --job-name=qm9-train
#SBATCH --gres=gpu:1
#SBATCH --ntasks-per-node=1
#SBATCH --time=48:00:00
#SBATCH --exclude=master
#SBATCH --mem=80GB
#SBATCH --cpus-per-task=2
#SBATCH --partition=gpu
#SBATCH --output=./logs/%A_%x_out.log
#SBATCH --error=./logs/%A_%x_error.log
# Train one experiment config, then run the final eval. Normally submitted by slurm/qm9/submit_all.sh.
#
#   sbatch slurm/qm9/train.sh configs/experiments/qm9/mega_large/mh_const.yaml
#   sbatch slurm/qm9/train.sh flowmol/mh_conf                     # short form: configs/experiments/qm9/<...>.yaml
#   sbatch slurm/qm9/train.sh flowmol/mh_conf --set mol_fm.seal_config.conf_hedge_eta=30
#   HEDGE_ETA=30 EPOCHS=50 sbatch slurm/qm9/train.sh flowmol/mh_conf
#
# Overrides (applied on top of the config; empty = keep the config's value):
#   SEED, EPOCHS, BATCH_SIZE, EW (energy_weight), LL (lr_loss), TRAIN_MODE, DELTA_COMBINE,
#   DELTA_TERMS (e.g. "[rmse,bond]"), MH_TRUNK (trunk_mode), CONF_MODE, CONF_WEIGHTING, HEDGE_ETA, HEDGE_GAMMA,
#   OBJECTIVE (megalodon fm|diffusion), BEST_METRIC / BEST_MODE (checkpointing.monitor / mode),
#   TOPK (keep and evaluate the best TOPK checkpoints), RUN_NAME (wandb.name), SET ("key.path=value key.path=value"),
#   plus any train.py arguments after the config.
# The merged config, with these overrides, is saved as outputs/{jobid}/config.yaml.

set -euo pipefail
: "${SLURM_JOB_ID:?}"
: "${SLURM_SUBMIT_DIR:?}"

cd "$SLURM_SUBMIT_DIR"

CONFIG="${1:?usage: slurm/qm9/train.sh <experiment config> [train.py args...]}"
shift
if [[ ! -f "${CONFIG}" ]]; then
  CONFIG="configs/experiments/qm9/${CONFIG%.yaml}.yaml"
fi
if [[ ! -f "${CONFIG}" ]]; then
  echo "ERROR: config not found: ${CONFIG}" >&2
  exit 1
fi

# Megalodon needs seal3ds_mol (torch_geometric etc.); FlowMol runs in either env.
case "${CONFIG}" in
  */mega*) DEFAULT_ENV=seal3ds_mol ;;
  *) DEFAULT_ENV=flowmol_bw ;;
esac
source /data9/dohoonkim/miniconda3/etc/profile.d/conda.sh
conda activate "${ENV_NAME:-${DEFAULT_ENV}}"
export PYTHONPATH="$PWD:$PWD/tasknet${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1

overrides=()
add() { [[ -n "${2}" ]] && overrides+=("${1}=${2}"); return 0; }
add training.trainer_args.max_epochs "${EPOCHS:-}"
add training.batch_size "${BATCH_SIZE:-}"
add mol_fm.seal_config.energy_weight "${EW:-}"
add mol_fm.seal_config.lr_loss "${LL:-}"
add mol_fm.seal_config.train_mode "${TRAIN_MODE:-}"
add mol_fm.seal_config.delta_combine "${DELTA_COMBINE:-}"
add mol_fm.seal_config.delta_terms "${DELTA_TERMS:-}"
add mol_fm.seal_config.trunk_mode "${MH_TRUNK:-}"
add mol_fm.seal_config.conf_mode "${CONF_MODE:-}"
add mol_fm.seal_config.conf_weighting "${CONF_WEIGHTING:-}"
add mol_fm.seal_config.conf_hedge_eta "${HEDGE_ETA:-}"
add mol_fm.seal_config.conf_hedge_gamma "${HEDGE_GAMMA:-}"
add megalodon.objective "${OBJECTIVE:-}"
add checkpointing.monitor "${BEST_METRIC:-}"
add checkpointing.mode "${BEST_MODE:-}"
add wandb.name "${RUN_NAME:-}"
# Keep the best TOPK checkpoints (best-epoch=NN.ckpt); evaluate.sh then scores each of them.
if [[ -n "${TOPK:-}" && "${TOPK}" != "1" ]]; then
  overrides+=("checkpointing.save_top_k=${TOPK}" "checkpointing.filename=best-{epoch:02d}")
fi
# shellcheck disable=SC2206
[[ -n "${SET:-}" ]] && overrides+=(${SET})

cmd=(python -u train.py --config "${CONFIG}" --seed "${SEED:-42}")
[[ ${#overrides[@]} -gt 0 ]] && cmd+=(--set "${overrides[@]}")
cmd+=("$@")

echo "# ${CONFIG}"
echo "${cmd[*]}"
"${cmd[@]}"

# Final eval (5000 molecules from each of the best TOPK checkpoints) into outputs/{jobid}/.
bash slurm/qm9/evaluate.sh "${SLURM_JOB_ID}"
