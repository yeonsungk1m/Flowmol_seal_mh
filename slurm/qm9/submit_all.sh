#!/usr/bin/env bash
# Submit QM9 experiments for one task-net, one Slurm job each.
#
#   bash slurm/qm9/submit_all.sh flowmol                       # all six for FlowMol
#   bash slurm/qm9/submit_all.sh mega_large mh_const mh_conf   # a subset
#   DRY_RUN=1 bash slurm/qm9/submit_all.sh mega_quick          # print sbatch lines only
#   HEDGE_ETA=30 bash slurm/qm9/submit_all.sh flowmol mh_conf  # override (see slurm/qm9/train.sh)
#
# Task-nets: the folders under configs/experiments/qm9/ (flowmol, mega_large, mega_quick).
# Environment variables are passed through to the jobs (--export=ALL).

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${REPO_ROOT}"
mkdir -p logs

TASKNET="${1:?usage: slurm/qm9/submit_all.sh <tasknet> [experiment ...]}"
shift
EXP_DIR="configs/experiments/qm9/${TASKNET}"
if [[ ! -d "${EXP_DIR}" ]]; then
  echo "unknown task-net: ${TASKNET} (use: $(ls configs/experiments/qm9 | tr '\n' ' '))" >&2
  exit 1
fi

ALL_EXPS=(baseline seal_single seal_multi mh_const mh_conf multi_lossnet)
if [[ $# -gt 0 ]]; then
  EXPS=("$@")
else
  EXPS=("${ALL_EXPS[@]}")
fi

for exp in "${EXPS[@]}"; do
  if [[ ! -f "${EXP_DIR}/${exp}.yaml" ]]; then
    echo "unknown experiment: ${exp} (use: ${ALL_EXPS[*]})" >&2
    exit 1
  fi
done

for exp in "${EXPS[@]}"; do
  cmd=(sbatch --export=ALL --job-name="qm9-${TASKNET}-${exp}" slurm/qm9/train.sh "${EXP_DIR}/${exp}.yaml")
  if [[ "${DRY_RUN:-0}" == "1" ]]; then
    echo "${cmd[*]}"
  else
    "${cmd[@]}"
  fi
done
