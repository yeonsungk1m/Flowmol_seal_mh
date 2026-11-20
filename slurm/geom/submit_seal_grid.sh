#!/usr/bin/env bash
# Submit the GEOM-Drugs SEAL comparison: FlowMol3 + GVP-GNN loss-net, regression, 10 epochs (9 jobs).
# Each job keeps the best 3 checkpoints (val_total_loss) and evaluates all three (5000 molecules each).
# A GEOM job uses 4 GPUs and 80 GB, the per-user QOS limit, so Slurm runs them one at a time by itself
# (the others wait with QOSMaxGRESPerUser).
#
#   bash slurm/geom/submit_seal_grid.sh                          # all 9
#   bash slurm/geom/submit_seal_grid.sh mh_branched              # names containing this text
#   DEPEND=afterok:277721 bash slurm/geom/submit_seal_grid.sh    # every job waits for this (e.g. prepare_geom.sh)
#   DRY_RUN=1 bash slurm/geom/submit_seal_grid.sh                # print the sbatch lines only
#
# Grid: no loss-net | one energy with the constraints merged (sum of normalized terms, logsumexp) |
# multihead shared / branched and multi-lossnet, each with constant (1/4) or discounted-Hedge head weights.
# Other env vars (SEED, EW, HEDGE_ETA, ...) are passed through (see slurm/geom/train.sh).
# A job that hits the 48 h limit is not resumed automatically: RESUME=<jobid> sbatch slurm/geom/train.sh <config>.

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${REPO_ROOT}"
mkdir -p logs

TOPK="${TOPK:-3}"
FILTER="${1:-}"
DEPEND="${DEPEND:-}"

# name | experiment file (configs/experiments/geom/flowmol/) | extra env for train.sh
GRID=(
  "baseline|baseline|"
  "seal_multi|seal_multi|TRAIN_MODE=regression"
  "seal_logsumexp|seal_logsumexp|TRAIN_MODE=regression"
  "mh_shared_const|mh_const|TRAIN_MODE=regression,MH_TRUNK=shared"
  "mh_shared_conf|mh_conf|TRAIN_MODE=regression,MH_TRUNK=shared"
  "mh_branched_const|mh_const|TRAIN_MODE=regression,MH_TRUNK=branched"
  "mh_branched_conf|mh_conf|TRAIN_MODE=regression,MH_TRUNK=branched"
  "multi_lossnet_const|multi_lossnet|TRAIN_MODE=regression"
  "multi_lossnet_conf|mh_conf|TRAIN_MODE=regression,MH_TRUNK=independent"
)

n=0
for entry in "${GRID[@]}"; do
  IFS='|' read -r name exp extra <<< "${entry}"
  [[ -n "${FILTER}" && "${name}" != *"${FILTER}"* ]] && continue
  export_list="ALL,TOPK=${TOPK},RUN_NAME=geom_flowmol_${name}${extra:+,${extra}}"
  cmd=(sbatch --parsable --export="${export_list}" --job-name="geom-flowmol-${name}")
  [[ -n "${DEPEND}" ]] && cmd+=(--dependency="${DEPEND}")
  cmd+=(slurm/geom/train.sh "configs/experiments/geom/flowmol/${exp}.yaml")
  if [[ "${DRY_RUN:-0}" == "1" ]]; then
    echo "${cmd[*]}"
  else
    echo "$("${cmd[@]}") geom-flowmol-${name}"
  fi
  n=$((n + 1))
done
echo "${n} job(s)"
