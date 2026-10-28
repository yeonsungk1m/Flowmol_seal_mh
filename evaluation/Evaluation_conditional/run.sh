#!/usr/bin/env bash
# Conditional evaluation.
#   bash evaluation/Evaluation_conditional/run.sh gold /path/to/test_mols.pkl
#   bash evaluation/Evaluation_conditional/run.sh generate baseline
#   bash evaluation/Evaluation_conditional/run.sh generate seal
#   bash evaluation/Evaluation_conditional/run.sh analyze
# Extra arguments are forwarded. --smoke is useful on generate and analyze.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${REPO_ROOT}"

# shellcheck source=/dev/null
source "${REPO_ROOT}/setup/common_env.sh"
activate_flowmol_env

export PYTHONPATH="${REPO_ROOT}:${REPO_ROOT}/tasknet${PYTHONPATH:+:$PYTHONPATH}"
CONFIG="${CONFIG:-${SCRIPT_DIR}/config.yaml}"
COMMAND="${1:-}"
shift || true

case "${COMMAND}" in
  gold)
    TORSION_MOLS="${1:-}"
    if [[ -z "${TORSION_MOLS}" ]]; then
      echo "Usage: run.sh gold /path/to/test_mols.pkl" >&2
      exit 1
    fi
    shift
    python "${SCRIPT_DIR}/build_gold.py" --config "${CONFIG}" --torsion_mols "${TORSION_MOLS}" "$@"
    ;;
  generate)
    RUN_NAME="${1:-}"
    if [[ -z "${RUN_NAME}" ]]; then
      echo "Usage: run.sh generate <run name>" >&2
      exit 1
    fi
    shift
    python "${SCRIPT_DIR}/generate.py" --config "${CONFIG}" --run "${RUN_NAME}" "$@"
    ;;
  analyze)
    python "${SCRIPT_DIR}/analyze.py" --config "${CONFIG}" "$@"
    ;;
  *)
    echo "Usage: run.sh gold|generate|analyze ..." >&2
    exit 1
    ;;
esac
