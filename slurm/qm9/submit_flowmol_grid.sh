#!/usr/bin/env bash
# Submit every FlowMol3 + gvpgnn loss-net combination on QM9, one Slurm job each (17 jobs).
# Each job keeps the best 3 checkpoints (val_total_loss) and evaluates all three (5000 molecules each).
#
#   bash slurm/qm9/submit_flowmol_grid.sh                    # all 17
#   bash slurm/qm9/submit_flowmol_grid.sh mh_branched_conf   # names containing this text
#   DRY_RUN=1 bash slurm/qm9/submit_flowmol_grid.sh          # print the sbatch lines only
#
# Grid: baseline + {single constraint, multi constraint merged, multihead shared / branched,
# multi lossnet} x {constant weights, Hedge confidence (multihead only)} x {regression, margin}.
# Other env vars (SEED, EW, HEDGE_ETA, ...) are passed through (see slurm/qm9/train.sh).

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${REPO_ROOT}"
mkdir -p logs

TOPK="${TOPK:-3}"
FILTER="${1:-}"

# name | experiment file (configs/experiments/qm9/flowmol/) | extra env for train.sh
GRID=(
  "baseline|baseline|"
  "single_reg|seal_single|TRAIN_MODE=regression"
  "single_margin|seal_single|TRAIN_MODE=margin"
  "multi_reg|seal_multi|TRAIN_MODE=regression"
  "multi_margin|seal_multi|TRAIN_MODE=margin"
  "mh_shared_const_reg|mh_const|TRAIN_MODE=regression,MH_TRUNK=shared"
  "mh_shared_const_margin|mh_const|TRAIN_MODE=margin,MH_TRUNK=shared"
  "mh_shared_conf_reg|mh_conf|TRAIN_MODE=regression,MH_TRUNK=shared"
  "mh_shared_conf_margin|mh_conf|TRAIN_MODE=margin,MH_TRUNK=shared"
  "mh_branched_const_reg|mh_const|TRAIN_MODE=regression,MH_TRUNK=branched"
  "mh_branched_const_margin|mh_const|TRAIN_MODE=margin,MH_TRUNK=branched"
  "mh_branched_conf_reg|mh_conf|TRAIN_MODE=regression,MH_TRUNK=branched"
  "mh_branched_conf_margin|mh_conf|TRAIN_MODE=margin,MH_TRUNK=branched"
  "multi_lossnet_const_reg|multi_lossnet|TRAIN_MODE=regression"
  "multi_lossnet_const_margin|multi_lossnet|TRAIN_MODE=margin"
  "multi_lossnet_conf_reg|mh_conf|TRAIN_MODE=regression,MH_TRUNK=independent"
  "multi_lossnet_conf_margin|mh_conf|TRAIN_MODE=margin,MH_TRUNK=independent"
)

n=0
for entry in "${GRID[@]}"; do
  IFS='|' read -r name exp extra <<< "${entry}"
  [[ -n "${FILTER}" && "${name}" != *"${FILTER}"* ]] && continue
  export_list="ALL,TOPK=${TOPK},RUN_NAME=qm9_flowmol_${name}${extra:+,${extra}}"
  cmd=(sbatch --exclude=master --export="${export_list}" --job-name="qm9-flowmol-${name}"
       slurm/qm9/train.sh "configs/experiments/qm9/flowmol/${exp}.yaml")
  if [[ "${DRY_RUN:-0}" == "1" ]]; then
    echo "${cmd[*]}"
  else
    "${cmd[@]}"
  fi
  n=$((n + 1))
done
echo "${n} job(s)"
