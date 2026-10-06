# Shared conda / wandb helpers for train & eval scripts.
# Usage: source "$(dirname "$0")/setup/common_env.sh"  (from repo root scripts)
#    or: source "${REPO_ROOT}/setup/common_env.sh"

# Env name or prefix to activate; build it with setup/build_env_pro6000.sh.
FLOWMOL_ENV="${FLOWMOL_ENV:-flowmol_bw}"

activate_flowmol_env() {
  if [[ "${CONDA_DEFAULT_ENV:-}" == "${FLOWMOL_ENV}" || "${CONDA_PREFIX:-}" == "${FLOWMOL_ENV}" ]]; then
    return 0
  fi
  if [[ -f "${HOME}/.conda/etc/profile.d/conda.sh" ]]; then
    # shellcheck source=/dev/null
    set +u
    # shellcheck source=/dev/null
    source "${HOME}/.conda/etc/profile.d/conda.sh"
    conda activate "${FLOWMOL_ENV}"
    set -u
  elif command -v conda >/dev/null 2>&1; then
    set +u
    eval "$(conda shell.bash hook)"
    conda activate "${FLOWMOL_ENV}"
    set -u
  else
    echo "ERROR: conda not found. Create/activate env '${FLOWMOL_ENV}' first (see REPRODUCE.md)." >&2
    exit 1
  fi
}

# wandb: do not hardcode API keys. Use `wandb login` or export WANDB_API_KEY.
# Override entity/project via WANDB_ENTITY / WANDB_PROJECT.
setup_wandb_env() {
  export WANDB__SAVE_REQUIREMENTS="${WANDB__SAVE_REQUIREMENTS:-false}"
  export WANDB_PROJECT="${WANDB_PROJECT:-flowmol}"
  export WANDB_MODE="${WANDB_MODE:-online}"
  # Empty entity => train.py drops it and uses the logged-in default account
  export WANDB_ENTITY="${WANDB_ENTITY:-}"
}

# flowmol (task net) lives under tasknet/, lossnet/ at the repo root; works even if the
# env still holds an editable install from the old flat layout.
_SEAL_REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="${_SEAL_REPO_ROOT}:${_SEAL_REPO_ROOT}/tasknet${PYTHONPATH:+:$PYTHONPATH}"
