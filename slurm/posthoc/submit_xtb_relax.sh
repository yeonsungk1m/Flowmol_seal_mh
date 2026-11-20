#!/usr/bin/env bash
# Sharded GFN2-xTB relaxation (slurm/posthoc/xtb_relax.sh): N_SHARDS array tasks per <run>:<stem>,
# then one MERGE job (afterok) that concatenates the shards, writes <stem>_xtb_relax.{txt,pkl} and adds
# those columns to the matching row of outputs/<run>/test_metrics.csv.
# Called at the end of slurm/qm9/evaluate.sh; by hand:
#
#   RUNS="274919:best_5k" bash slurm/posthoc/submit_xtb_relax.sh
#   RUNS="284401:best_5k 284401:top2_5k 284401:top3_5k" AFTER=<jobid> bash slurm/posthoc/submit_xtb_relax.sh
#   DRY_RUN=1 RUNS=... bash slurm/posthoc/submit_xtb_relax.sh  # print the sbatch lines only

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${REPO_ROOT}"
mkdir -p logs

RUNS="${RUNS:?RUNS must list <run>:<stem> entries}"
N_SHARDS="${N_SHARDS:-8}"   # >= 2 (the merge job reads the shard files)
AFTER="${AFTER:-}"          # job id to wait for (afterany); empty = no wait
read -r -a RUN_LIST <<< "${RUNS}"
N_TASKS=$(( ${#RUN_LIST[@]} * N_SHARDS ))

dep=()
[[ -n "${AFTER}" ]] && dep=(--dependency="afterany:${AFTER}")
shard_cmd=(sbatch --parsable --array="0-$((N_TASKS - 1))%4" "${dep[@]+"${dep[@]}"}"
           --export="ALL,RUNS=${RUNS},N_SHARDS=${N_SHARDS}" --job-name=xtb-relax-shard slurm/posthoc/xtb_relax.sh)

if [[ "${DRY_RUN:-0}" == "1" ]]; then
  printf '%q ' "${shard_cmd[@]}"; echo
  echo "sbatch --dependency=afterok:<shard job> --export=ALL,RUNS=${RUNS},N_SHARDS=${N_SHARDS},MERGE=1 --job-name=xtb-relax-merge --output=./logs/%A_%x_out.log --error=./logs/%A_%x_error.log slurm/posthoc/xtb_relax.sh"
  exit 0
fi

SHARD_JOB="$("${shard_cmd[@]}")"
MERGE_JOB="$(sbatch --parsable --dependency="afterok:${SHARD_JOB}" \
  --export="ALL,RUNS=${RUNS},N_SHARDS=${N_SHARDS},MERGE=1" --job-name=xtb-relax-merge \
  --output=./logs/%A_%x_out.log --error=./logs/%A_%x_error.log slurm/posthoc/xtb_relax.sh)"
echo "${SHARD_JOB} xtb-relax-shard (${N_TASKS} tasks: ${RUNS}, ${N_SHARDS} shards each)"
echo "${MERGE_JOB} xtb-relax-merge (after ${SHARD_JOB})"
