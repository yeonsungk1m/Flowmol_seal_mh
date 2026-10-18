#!/bin/bash
# GBI before/after evaluation of one checkpoint over N_REPEATS seeds:
#   N_REPEATS x slurm/posthoc/gbi_eval.sh                 (1 GPU each, PARALLEL lanes chained with afterany)
#   for each of before/ and after/:
#     1         x eval_metrics_cpu.sbatch            (afterany: all GBI jobs)
#     N_REPEATS x eval_xtb_rmsd_1seed.sbatch         (afterany: that seed's GBI job)
#     1         x eval_xtb_rmsd_agg.sbatch           (afterany: that side's xtb jobs)
# Then compare with:
#   python evaluation/compare_gbi_metrics.py <EVAL_DIR>
#
# Usage:
#   bash slurm/posthoc/submit_gbi_eval.sh <checkpoint.ckpt> <eval_name> <pos|weight>
# Optional env:
#   N_REPEATS=5  SEED_BASE=42  N_MOLS=1000  SAVE_PREFIX=flowmol_eval_1k  PARALLEL=2
#   BATCH_SIZE  GBI_ARGS  N_TIMESTEPS   (passed to slurm/posthoc/gbi_eval.sh)
#   SKIP_XTB=1  (validity / PoseBusters / energy JS only)
#   EVAL_DIR=<default: <run_dir>/samples/gbi_<mode>_<eval_name>>

set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${REPO}"

CHECKPOINT="${1:?usage: $0 <checkpoint.ckpt> <eval_name> <pos|weight>}"
EVAL_NAME="${2:?usage: $0 <checkpoint.ckpt> <eval_name> <pos|weight>}"
MODE="${3:?usage: $0 <checkpoint.ckpt> <eval_name> <pos|weight>}"
[[ -f "${CHECKPOINT}" ]] || { echo "ERROR: missing ${CHECKPOINT}" >&2; exit 1; }
[[ "${MODE}" == pos || "${MODE}" == weight ]] || { echo "ERROR: mode must be pos or weight" >&2; exit 1; }

N_REPEATS="${N_REPEATS:-5}"
SEED_BASE="${SEED_BASE:-42}"
N_MOLS="${N_MOLS:-1000}"
SAVE_PREFIX="${SAVE_PREFIX:-flowmol_eval_1k}"
PARALLEL="${PARALLEL:-2}"
SKIP_XTB="${SKIP_XTB:-0}"
RUN_DIR="$(dirname "$(dirname "$(realpath "${CHECKPOINT}")")")"
EVAL_DIR="${EVAL_DIR:-${RUN_DIR}/samples/gbi_${MODE}_${EVAL_NAME}}"
mkdir -p "${EVAL_DIR}/before" "${EVAL_DIR}/after"

COMMON="ALL,SEED_BASE=${SEED_BASE},N_REPEATS=${N_REPEATS},N_MOLS=${N_MOLS},SAVE_PREFIX=${SAVE_PREFIX}"
GBI_EXPORT="${COMMON},MODE=${MODE},CHECKPOINT=${CHECKPOINT},EVAL_DIR=${EVAL_DIR}"
[[ -n "${BATCH_SIZE:-}" ]] && GBI_EXPORT+=",BATCH_SIZE=${BATCH_SIZE}"
[[ -n "${N_TIMESTEPS:-}" ]] && GBI_EXPORT+=",N_TIMESTEPS=${N_TIMESTEPS}"
# GBI_ARGS has spaces, so it reaches the job through --export=ALL rather than the list.
if [[ -n "${GBI_ARGS:-}" ]]; then
  export GBI_ARGS
fi

echo "checkpoint=${CHECKPOINT}"
echo "mode=${MODE} eval_dir=${EVAL_DIR}"

GBI_JOBS=()
for ((rep=0; rep<N_REPEATS; rep++)); do
  seed=$((SEED_BASE + rep))
  lane_dep=()
  if ((rep >= PARALLEL)); then
    lane_dep=(--dependency="afterany:${GBI_JOBS[rep - PARALLEL]}")
  fi
  gj=$(sbatch --parsable --job-name="fm3-gbi-${MODE}-${EVAL_NAME}-s${seed}" \
    "${lane_dep[@]}" \
    --export="${GBI_EXPORT},REP=${rep}" \
    slurm/posthoc/gbi_eval.sh)
  GBI_JOBS+=("${gj}")
  echo "  seed ${seed}: gbi ${gj}"
done
ALL_GBI="$(IFS=:; echo "${GBI_JOBS[*]}")"

for side in before after; do
  side_dir="${EVAL_DIR}/${side}"
  mj=$(sbatch --parsable --job-name="cpu-metrics-gbi-${EVAL_NAME}-${side}" \
    --dependency="afterany:${ALL_GBI}" \
    --export="${COMMON},EVAL_DIR=${side_dir}" \
    scripts/eval_metrics_cpu.sbatch)
  echo "  ${side}: metrics ${mj}"
  if [[ "${SKIP_XTB}" == 1 ]]; then
    continue
  fi
  XTB_JOBS=()
  for ((rep=0; rep<N_REPEATS; rep++)); do
    xj=$(sbatch --parsable --job-name="cpu-xtb-gbi-${EVAL_NAME}-${side}-s$((SEED_BASE + rep))" \
      --dependency="afterany:${GBI_JOBS[rep]}" \
      --export="${COMMON},EVAL_DIR=${side_dir},REP=${rep}" \
      scripts/eval_xtb_rmsd_1seed.sbatch)
    XTB_JOBS+=("${xj}")
  done
  aj=$(sbatch --parsable --job-name="cpu-xtb-agg-gbi-${EVAL_NAME}-${side}" \
    --dependency="afterany:$(IFS=:; echo "${XTB_JOBS[*]}")" \
    --export="${COMMON},EVAL_DIR=${side_dir}" \
    scripts/eval_xtb_rmsd_agg.sbatch)
  echo "  ${side}: xtb ${XTB_JOBS[*]} -> agg ${aj}"
done

echo
echo "when finished:"
echo "  python -u evaluation/compare_gbi_metrics.py ${EVAL_DIR}"
