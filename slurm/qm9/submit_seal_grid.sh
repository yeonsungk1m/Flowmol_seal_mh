#!/usr/bin/env bash
# Submit the QM9 SEAL comparison: FlowMol3 + GVP-GNN loss-net, regression, 20 epochs, negatives on (8 jobs).
# Constraints [bond, angle, dihedral, clash] (no rmse). Each job keeps the best 3 checkpoints
# (val_total_loss) and evaluates all three (5000 molecules each). The no-loss-net baseline is not
# submitted (reuse outputs/274919).
#
#   bash slurm/qm9/submit_seal_grid.sh                  # all 8, priority runs first
#   bash slurm/qm9/submit_seal_grid.sh conf             # names containing this text
#   DRY_RUN=1 bash slurm/qm9/submit_seal_grid.sh        # print the sbatch lines only
#   HEDGE_GAMMA=0.3 bash slurm/qm9/submit_seal_grid.sh _conf    # the 3 Hedge runs with another gamma
#   SEED=1 bash slurm/qm9/submit_seal_grid.sh           # all 8 with another seed
#
# No dependencies: the per-user QOS limit (4 GPUs) holds the rest in the queue, and they start in
# submission order, so the priority runs (logsumexp and the three Hedge runs) are submitted first.
# Other env vars (SEED, EW, HEDGE_ETA, ...) are passed through (see slurm/qm9/train.sh).

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${REPO_ROOT}"
mkdir -p logs

TOPK="${TOPK:-3}"
FILTER="${1:-}"

# name | experiment file (configs/experiments/qm9/flowmol/) | extra env for train.sh
GRID=(
  # priority
  "seal_logsumexp|seal_logsumexp|TRAIN_MODE=regression"
  "mh_shared_conf|mh_conf|TRAIN_MODE=regression,MH_TRUNK=shared"
  "mh_branched_conf|mh_conf|TRAIN_MODE=regression,MH_TRUNK=branched"
  "multi_lossnet_conf|mh_conf|TRAIN_MODE=regression,MH_TRUNK=independent"
  # comparisons
  "seal_multi|seal_multi|TRAIN_MODE=regression"
  "mh_shared_const|mh_const|TRAIN_MODE=regression,MH_TRUNK=shared"
  "mh_branched_const|mh_const|TRAIN_MODE=regression,MH_TRUNK=branched"
  "multi_lossnet_const|multi_lossnet|TRAIN_MODE=regression"
)

n=0
for entry in "${GRID[@]}"; do
  IFS='|' read -r name exp extra <<< "${entry}"
  [[ -n "${FILTER}" && "${name}" != *"${FILTER}"* ]] && continue
  # wandb name carries HEDGE_GAMMA / SEED when given, e.g. qm9_flowmol_mh_shared_conf_g0.3_seed1
  run_name="qm9_flowmol_${name}${HEDGE_GAMMA:+_g${HEDGE_GAMMA}}${SEED:+_seed${SEED}}"
  export_list="ALL,TOPK=${TOPK},RUN_NAME=${run_name}${extra:+,${extra}}"
  cmd=(sbatch --parsable --exclude=master,n01,n02 --export="${export_list}" --job-name="qm9-flowmol-${name}"
       slurm/qm9/train.sh "configs/experiments/qm9/flowmol/${exp}.yaml")
  if [[ "${DRY_RUN:-0}" == "1" ]]; then
    echo "${cmd[*]}"
  else
    echo "$("${cmd[@]}") qm9-flowmol-${name}"
  fi
  n=$((n + 1))
done
echo "${n} job(s)"
