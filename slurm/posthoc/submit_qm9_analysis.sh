#!/usr/bin/env bash
# Submit both QM9 analyses (all CPU jobs on master, no training or sampling):
#   1. Hedge gamma sweep table (one job, starts right away).
#   2. SEAL vs baseline per PoseBusters check: PoseBusters full report on each run's rank-1
#      samples (array, one task per run), then the table job once all tasks finished.
#
#   bash slurm/posthoc/submit_qm9_analysis.sh
#   DRY_RUN=1 bash slurm/posthoc/submit_qm9_analysis.sh     # print the sbatch lines only
#
# Results: outputs/<hedge job id>/results_hedge.csv
#          outputs/<pb table job id>/results_pb_pass.csv, results_pb_raw.csv
# CPUs: hedge job 1 + up to 3 PoseBusters tasks x 2 = 7 (per-user limit 8).

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${REPO_ROOT}"
mkdir -p logs

# Constraints [bond, angle, dihedral, clash] (no rmse); clash only uses [clash].
# baseline | single-head logsumexp | multi-head shared Const | multi-head shared Hedge (gamma 0.5) | clash only
PB_RUNS="274919 281307 281312 281308 283952"
# Per trunk (shared, branched, multi-lossnet): Const, Hedge gamma = 0, 0.3, 0.5, 1.0
HEDGE_RUNS="281312 285161 285158 281308 285155
            281313 285162 285159 281309 285156
            281314 285163 285160 281310 285157"
HEDGE_RUNS="$(echo ${HEDGE_RUNS})"  # one line

read -r -a pb_list <<< "${PB_RUNS}"
n_pb=${#pb_list[@]}

submit() {
  if [[ "${DRY_RUN:-0}" == "1" ]]; then
    echo "$*" >&2
    echo "<jobid>"
  else
    "$@"
  fi
}

hedge_job=$(MODE=hedge RUNS="${HEDGE_RUNS}" submit sbatch --parsable slurm/posthoc/qm9_analysis_tables.sh)
echo "hedge table: ${hedge_job}"

pb_job=$(RUNS="${PB_RUNS}" submit sbatch --parsable --array="0-$((n_pb - 1))%3" slurm/posthoc/pb_full_report.sh)
echo "PoseBusters full report (${n_pb} runs): ${pb_job}"

table_job=$(MODE=pb RUNS="${PB_RUNS}" PB_DIR="outputs/${pb_job}" \
  submit sbatch --parsable --dependency="afterok:${pb_job}" slurm/posthoc/qm9_analysis_tables.sh)
echo "PB table (after ${pb_job}): ${table_job}"
