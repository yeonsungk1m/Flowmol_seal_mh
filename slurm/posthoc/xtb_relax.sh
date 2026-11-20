#!/usr/bin/env bash
#SBATCH --job-name=xtb-relax
#SBATCH --nodelist=master
#SBATCH --ntasks-per-node=1
#SBATCH --time=48:00:00
#SBATCH --mem=80GB
#SBATCH --cpus-per-task=2
#SBATCH --partition=gpu
#SBATCH --output=./logs/%A_%a_%x_out.log
#SBATCH --error=./logs/%A_%a_%x_error.log
# The FlowMol3 paper's relaxation metrics (Med. dE_relax, Med. Relax RMSD) with GFN2-xTB, CPU only,
# following evaluation/fm3_evals/readme.md:
# xtb_optimization.py (xtb --opt per molecule) -> rmsd_energy.py (per-subset medians, mean and ci95).
#
# RUNS lists <run>[:<stem>] (stem default STEM, which defaults to best_5k).
#   One array task per run (QM9):
#     RUNS="274919 281307 281312 281308 283952" sbatch --array=0-4%4 slurm/posthoc/xtb_relax.sh
#   Large molecules (GEOM): N_SHARDS tasks per run, then one MERGE job; slurm/posthoc/submit_xtb_relax.sh
#   submits both. Shards are contiguous blocks of the sample file and are concatenated back in order,
#   so the 5 subsets are the same as without sharding.
#
# Input:  outputs/<run>/data/<stem>.sdf (written by slurm/qm9/evaluate.sh)
# Output: outputs/<run>/data/<stem>_xtb_opt.sdf, <stem>_xtb_init.sdf (molecules xTB optimized),
#         <stem>_xtb_relax.{txt,pkl}: med_energy_gain (= paper dE_relax, kcal/mol), med_rmsd, ... with _ci95
#         (sharded: per-shard files in outputs/<run>/data/<stem>_xtb_shards/)
#         The same values are added as columns to that checkpoint's row of outputs/<run>/test_metrics.csv
#         (best_5k = rank 1, topN_5k = rank N).
# xtb lives in its own env (/data9/dohoonkim/.conda/envs/xtb); only its bin is appended to PATH.

set -euo pipefail
: "${SLURM_JOB_ID:?}"
: "${SLURM_SUBMIT_DIR:?}"

cd "$SLURM_SUBMIT_DIR"

source /data9/dohoonkim/miniconda3/etc/profile.d/conda.sh
conda activate "${ENV_NAME:-flowmol_bw}"
export PYTHONUNBUFFERED=1

XTBHOME="${XTBHOME:-/data9/dohoonkim/.conda/envs/xtb}"
export PATH="${PATH}:${XTBHOME}/bin"
export XTBPATH="${XTBHOME}/share/xtb"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}" MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK}" OMP_STACKSIZE=1G
ulimit -s unlimited || true

read -r -a RUN_LIST <<< "${RUNS:?RUNS must list training job ids}"
DEFAULT_STEM="${STEM:-best_5k}"
N_SHARDS="${N_SHARDS:-1}"
N_SUBSETS="${N_SUBSETS:-5}"
GEOM=evaluation/fm3_evals/geometry

summarize() {  # $1 = outputs/<run>/data/<stem>
  python -u "${GEOM}/rmsd_energy.py" --init_sdf "$1_xtb_init.sdf" --opt_sdf "$1_xtb_opt.sdf" \
    --n_subsets "${N_SUBSETS}" --output_file "$1_xtb_relax"
  # Add the xTB columns to the checkpoint's row in test_metrics.csv (written by slurm/qm9/evaluate.sh).
  python -u - "$1" <<'PY'
import pickle, re, sys
from pathlib import Path
import pandas as pd
base = Path(sys.argv[1])
csv = base.parent.parent / 'test_metrics.csv'
m = re.fullmatch(r'(best|top(\d+))_5k', base.name)
if not (csv.exists() and m):
    sys.exit(f'# {csv} or the rank of {base.name} not found; test_metrics.csv not updated')
rank = int(m.group(2) or 1)
df = pd.read_csv(csv)
if not (df['rank'] == rank).any():
    sys.exit(f'# rank {rank} not in {csv}; not updated')
with open(f'{base}_xtb_relax.pkl', 'rb') as f:
    for k, v in pickle.load(f).items():
        df.loc[df['rank'] == rank, k] = float(v)
df.to_csv(csv, index=False)
print(f'# {csv}: xTB columns added to rank {rank}')
PY
}

# MERGE=1 (no array): concatenate each run's shards in order, then summarize.
if [[ "${MERGE:-0}" == "1" ]]; then
  for entry in "${RUN_LIST[@]}"; do
    IFS=: read -r RUN STEM <<< "${entry}"; STEM="${STEM:-${DEFAULT_STEM}}"
    BASE="outputs/${RUN}/data/${STEM}"
    : > "${BASE}_xtb_opt.sdf"; : > "${BASE}_xtb_init.sdf"
    for ((k = 0; k < N_SHARDS; k++)); do
      SH="${BASE}_xtb_shards/shard${k}"
      [[ -f "${SH}_opt.sdf" ]] || { echo "WARNING: ${SH}_opt.sdf missing (no molecule optimized in shard ${k})"; continue; }
      cat "${SH}_opt.sdf" >> "${BASE}_xtb_opt.sdf"
      cat "${SH}_init.sdf" >> "${BASE}_xtb_init.sdf"
    done
    echo "# run ${RUN}: merged ${N_SHARDS} shards -> ${BASE}_xtb_relax.txt"
    summarize "${BASE}"
  done
  echo "done=$(date)"
  exit 0
fi

TASK="${SLURM_ARRAY_TASK_ID:?run as an array job}"
IFS=: read -r RUN STEM <<< "${RUN_LIST[$((TASK / N_SHARDS))]}"
STEM="${STEM:-${DEFAULT_STEM}}"
BASE="outputs/${RUN}/data/${STEM}"

if [[ "${N_SHARDS}" == "1" ]]; then
  echo "# run ${RUN}: ${BASE}.sdf -> ${BASE}_xtb_relax.txt (host=$(hostname) xtb=$(command -v xtb) start=$(date))"
  python -u "${GEOM}/xtb_optimization.py" --input_sdf "${BASE}.sdf" \
    --output_sdf "${BASE}_xtb_opt.sdf" --init_sdf "${BASE}_xtb_init.sdf"
  summarize "${BASE}"
else
  K=$((TASK % N_SHARDS))
  SH="${BASE}_xtb_shards/shard${K}"
  mkdir -p "${BASE}_xtb_shards"
  # Contiguous block K of N_SHARDS, split on SDF record ends (molecules are copied byte for byte).
  python - "${BASE}.sdf" "${SH}.sdf" "${K}" "${N_SHARDS}" <<'PY'
import sys
src, dst, k, n = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
recs = [r for r in open(src).read().split('$$$$\n') if r.strip()]
lo, hi = k * len(recs) // n, (k + 1) * len(recs) // n
open(dst, 'w').write(''.join(r + '$$$$\n' for r in recs[lo:hi]))
print(f'# shard {k}/{n}: molecules {lo}..{hi - 1} of {len(recs)}')
PY
  echo "# run ${RUN} shard ${K}/${N_SHARDS}: ${SH}.sdf (host=$(hostname) xtb=$(command -v xtb) start=$(date))"
  python -u "${GEOM}/xtb_optimization.py" --input_sdf "${SH}.sdf" \
    --output_sdf "${SH}_opt.sdf" --init_sdf "${SH}_init.sdf"
fi
echo "done=$(date)"
