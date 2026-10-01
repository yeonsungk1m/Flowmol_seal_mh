#!/bin/bash
# Build the `flowmol_bw` env: PyTorch 2.7.1 + CUDA 12.8, runs on Blackwell GPUs
# (RTX PRO 6000, sm_120) as well as Ampere / Ada / Hopper.
# The default `flowmol` env (PyTorch 2.2 + CUDA 12.1) has no sm_120 kernels.
#
# Requirements: Linux x86_64, conda (or mamba), an NVIDIA driver for CUDA 12 (>= 570 on Blackwell GPUs).
# Exact package versions are pinned in scripts/flowmol_bw.lock.txt.
#
# Usage:
#   bash scripts/build_env_pro6000.sh
#   ENV_PREFIX=/path/to/env bash scripts/build_env_pro6000.sh
#   CUDA_TOOLKIT=/path/to/cuda-12.8 bash scripts/build_env_pro6000.sh   # reuse an existing toolkit
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LOCK="${REPO_ROOT}/scripts/flowmol_bw.lock.txt"

CONDA="${CONDA_EXE:-$(command -v conda || command -v mamba || true)}"
if [[ -z "${CONDA}" ]]; then
  echo "conda not found; set CONDA_EXE=/path/to/bin/conda" >&2
  exit 1
fi

ENV_PREFIX="${ENV_PREFIX:-$("${CONDA}" info --base)/envs/flowmol_bw}"
if [[ -e "${ENV_PREFIX}" ]]; then
  echo "${ENV_PREFIX} already exists; remove it or set ENV_PREFIX" >&2
  exit 1
fi

"${CONDA}" create -p "${ENV_PREFIX}" python=3.11.16 pip --override-channels -c conda-forge -y
PY="${ENV_PREFIX}/bin/python"

# The PyTorch index does not host the pinned setuptools; get it from PyPI first.
"${PY}" -m pip install -c "${LOCK}" setuptools wheel
"${PY}" -m pip install -c "${LOCK}" torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
# The DGL 2.4 wheel declares torch<=2.4.0; --no-deps keeps torch 2.7.1 (works at runtime).
"${PY}" -m pip install --no-deps dgl==2.4.0+cu124 -f https://data.dgl.ai/wheels/torch-2.4/cu124/repo.html

# torch_scatter is built from source: PyG's cu128 wheels need GLIBC >= 2.32.
# The CUDA 12.8 compiler and gcc go into a throwaway env so the runtime env stays minimal.
BUILD_TOOLS=""
if [[ -z "${CUDA_TOOLKIT:-}" ]]; then
  BUILD_TOOLS="${ENV_PREFIX}_buildtools"
  rm -rf "${BUILD_TOOLS}"
  "${CONDA}" create -p "${BUILD_TOOLS}" --override-channels -c conda-forge -y \
    cuda-version=12.8 cuda-nvcc=12.8.93 cuda-cudart-dev=12.8.90 \
    libcublas-dev=12.8.5.5 libcusparse-dev=12.5.8.93 libcusolver-dev=11.7.3.90 \
    gcc_linux-64=13 gxx_linux-64=13
  CUDA_TOOLKIT="${BUILD_TOOLS}"
fi
CUDA_TARGET="${CUDA_TOOLKIT}/targets/x86_64-linux"
HOST_CXX="$(ls "${CUDA_TOOLKIT}"/bin/x86_64-conda-linux-gnu-c++ 2>/dev/null || command -v g++)"
HOST_CC="$(ls "${CUDA_TOOLKIT}"/bin/x86_64-conda-linux-gnu-cc 2>/dev/null || command -v gcc)"
CUDA_HOME="${CUDA_TOOLKIT}" PATH="${CUDA_TOOLKIT}/bin:${PATH}" FORCE_CUDA=1 \
  CC="${HOST_CC}" CXX="${HOST_CXX}" \
  CPATH="${CUDA_TARGET}/include" LIBRARY_PATH="${CUDA_TARGET}/lib:${CUDA_TARGET}/lib/stubs" \
  TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-8.0;8.6;8.9;9.0;10.0;12.0+PTX}" \
  MAX_JOBS="${MAX_JOBS:-16}" \
  "${PY}" -m pip install --no-cache-dir --no-build-isolation --no-deps --no-binary torch_scatter torch_scatter==2.1.2
if [[ -n "${BUILD_TOOLS}" ]]; then
  rm -rf "${BUILD_TOOLS}"
fi

# Versions follow environment.yml where they install on Python 3.11; exact pins come from the lock file.
"${PY}" -m pip install -c "${LOCK}" \
  "numpy<2" "pandas<2.3" "scipy<1.14" pyyaml einops matplotlib seaborn networkx tqdm \
  pytorch-lightning==2.1.3 torchmetrics==1.2.1 \
  rdkit==2025.3.2 posebusters==0.4.4 useful-rdkit-utils==0.3.12 \
  torch-ema==0.3 wandb==0.16.2 \
  "pydantic>=2" psutil requests packaging "setuptools<70"

# pyproject.toml pins Python <3.11; the cu128 torch / DGL stack here is on 3.11.
"${PY}" -m pip install -c "${LOCK}" --no-deps --ignore-requires-python -e "${REPO_ROOT}"

"${PY}" - "${LOCK}" <<'EOF'
import sys
import re
from importlib.metadata import distributions
import torch, dgl, pytorch_lightning, torch_scatter, rdkit, numpy
print("torch", torch.__version__, torch.version.cuda, torch.cuda.get_arch_list())
print("dgl", dgl.__version__, "pl", pytorch_lightning.__version__,
      "scatter", torch_scatter.__version__, "rdkit", rdkit.__version__, "numpy", numpy.__version__)
norm = lambda n: re.sub(r"[-_.]+", "-", n).lower()
lock = {}
for line in open(sys.argv[1]):
    line = line.strip()
    if line and not line.startswith("#"):
        name, ver = line.split("==")
        lock[norm(name)] = ver
installed = {norm(d.metadata["Name"]): d.version for d in distributions()}
installed.pop("pip", None)
installed.pop("flowmol", None)
diff = [f"{n}: lock {lock.get(n)}, installed {installed.get(n)}"
        for n in sorted(lock.keys() | installed.keys()) if lock.get(n) != installed.get(n)]
assert not diff, "\n".join(diff)
print(f"all {len(lock)} packages match the lock file")
import flowmol.models.flowmol  # noqa: F401
print("flowmol import ok")
EOF
