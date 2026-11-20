#!/usr/bin/env bash
# Submit the QM9 conformer-generation grid: the same settings as submit_seal_grid.sh plus the
# no-loss-net baseline, each with the 2D graph given (mol_fm.cond_feats=[a,c,e]) and fake atoms off.
#
#   bash slurm/qm9/submit_conditional_grid.sh            # all 9
#   bash slurm/qm9/submit_conditional_grid.sh conf       # names containing this text
#   DRY_RUN=1 bash slurm/qm9/submit_conditional_grid.sh  # print the sbatch lines only

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${REPO_ROOT}"
mkdir -p logs

TOPK="${TOPK:-3}"
FILTER="${1:-}"

# name | experiment file (configs/experiments/qm9/flowmol/) | extra env for train.sh
GRID=(
  "baseline|baseline|"
  "seal_logsumexp|seal_logsumexp|TRAIN_MODE=regression"
  "seal_multi|seal_multi|TRAIN_MODE=regression"
  "mh_shared_const|mh_const|TRAIN_MODE=regression,MH_TRUNK=shared"
  "mh_branched_const|mh_const|TRAIN_MODE=regression,MH_TRUNK=branched"
  "mh_shared_conf|mh_conf|TRAIN_MODE=regression,MH_TRUNK=shared"
  "mh_branched_conf|mh_conf|TRAIN_MODE=regression,MH_TRUNK=branched"
  "multi_lossnet_const|multi_lossnet|TRAIN_MODE=regression"
  "multi_lossnet_conf|mh_conf|TRAIN_MODE=regression,MH_TRUNK=independent"
)

n=0
for entry in "${GRID[@]}"; do
  IFS='|' read -r name exp extra <<< "${entry}"
  [[ -n "${FILTER}" && "${name}" != *"${FILTER}"* ]] && continue
  export_list="ALL,TOPK=${TOPK},RUN_NAME=qm9_flowmol_cond_${name}${extra:+,${extra}}"
  cmd=(sbatch --parsable --exclude=master --export="${export_list}" --job-name="qm9-flowmol-cond_${name}"
       slurm/qm9/train.sh "configs/experiments/qm9/flowmol/${exp}.yaml"
       --set 'mol_fm.cond_feats=[a,c,e]' 'mol_fm.fake_atom_p=0.0')
  if [[ "${DRY_RUN:-0}" == "1" ]]; then
    printf '%q ' "${cmd[@]}"; echo
  else
    echo "$("${cmd[@]}") qm9-flowmol-cond_${name}"
  fi
  n=$((n + 1))
done
echo "${n} job(s)"
