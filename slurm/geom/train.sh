#!/usr/bin/env bash
#SBATCH --job-name=geom-train
#SBATCH --gres=gpu:4
#SBATCH --ntasks-per-node=4
#SBATCH --time=48:00:00
#SBATCH --exclude=master,n01,n02
#SBATCH --mem=80GB
#SBATCH --cpus-per-task=2
#SBATCH --partition=gpu
#SBATCH --output=./logs/%A_%x_out.log
#SBATCH --error=./logs/%A_%x_error.log
# Train one GEOM-Drugs experiment on 4 GPUs (DDP, one task per GPU, as the official FlowMol3 run),
# then the final eval. Needs slurm/data/prepare_geom.sh first.
#
#   sbatch slurm/geom/train.sh flowmol/baseline           # configs/experiments/geom/flowmol/baseline.yaml
#   sbatch slurm/geom/train.sh mega_large/baseline        # Megalodon (env seal3ds_mol)
#   SEED=1 sbatch slurm/geom/train.sh flowmol/mh_conf
#   HEDGE_ETA=30 sbatch slurm/geom/train.sh flowmol/mh_conf
#   # new run that continues epoch/step/optimizer of a checkpoint trained elsewhere (here: baseline after epoch 6)
#   sbatch slurm/geom/train.sh flowmol/baseline --from-ckpt etc/weights/epoch=6-step=593046.ckpt
#
# A run may not finish its epochs within the 48 h limit. Continue it from outputs/<jobid>/checkpoints/last.ckpt
# (same output folder, same wandb run) with RESUME=<jobid of the first job>, e.g. chained:
#   jid=$(sbatch --parsable slurm/geom/train.sh flowmol/baseline)
#   sbatch --dependency=afterany:${jid} --export=ALL,RESUME=${jid} slurm/geom/train.sh flowmol/baseline
# On RESUME the run's saved config.yaml is used and the overrides below are ignored.
# The final eval runs only after training returns normally (not when the time limit kills the job).
#
# Overrides (same as slurm/qm9/train.sh; empty = keep the config's value):
#   SEED, EPOCHS, EW, LL, TRAIN_MODE, DELTA_COMBINE, DELTA_TERMS, MH_TRUNK, CONF_MODE, CONF_WEIGHTING,
#   HEDGE_ETA, HEDGE_GAMMA, OBJECTIVE (megalodon fm|diffusion), BEST_METRIC / BEST_MODE,
#   TOPK (keep and evaluate the best TOPK checkpoints), RUN_NAME (wandb.name), SET ("key.path=value ..."),
#   plus train.py arguments after the config.

set -euo pipefail
: "${SLURM_JOB_ID:?}"
: "${SLURM_SUBMIT_DIR:?}"

cd "$SLURM_SUBMIT_DIR"

CONFIG="${1:?usage: slurm/geom/train.sh <experiment config> [train.py args...]}"
shift
if [[ ! -f "${CONFIG}" ]]; then
  CONFIG="configs/experiments/geom/${CONFIG%.yaml}.yaml"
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
# srun does not inherit --cpus-per-task from sbatch on recent Slurm.
export SRUN_CPUS_PER_TASK="${SLURM_CPUS_PER_TASK}"

if [[ -n "${RESUME:-}" ]]; then
  RUN_ID="${RESUME}"
  cmd=(python -u train.py --resume "outputs/${RUN_ID}" --seed "${SEED:-42}" "$@")
else
  RUN_ID="${SLURM_JOB_ID}"
  overrides=()
  add() { [[ -n "${2}" ]] && overrides+=("${1}=${2}"); return 0; }
  add training.trainer_args.max_epochs "${EPOCHS:-}"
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
  # Keep the best TOPK checkpoints (best-epoch=NN-step=N.ckpt); evaluate.sh then scores each of them.
  if [[ -n "${TOPK:-}" && "${TOPK}" != "1" ]]; then
    overrides+=("checkpointing.save_top_k=${TOPK}" "checkpointing.filename=best-{epoch:02d}-{step}")
  fi
  # shellcheck disable=SC2206
  [[ -n "${SET:-}" ]] && overrides+=(${SET})
  cmd=(python -u train.py --config "${CONFIG}" --seed "${SEED:-42}")
  [[ ${#overrides[@]} -gt 0 ]] && cmd+=(--set "${overrides[@]}")
  cmd+=("$@")
fi

echo "# ${CONFIG} -> outputs/${RUN_ID}"
echo "srun ${cmd[*]}"
srun "${cmd[@]}"

# Final eval (5000 molecules from each of the best TOPK checkpoints) into outputs/${RUN_ID}/, on one GPU.
bash slurm/qm9/evaluate.sh "${RUN_ID}"
