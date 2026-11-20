#!/usr/bin/env bash
#SBATCH --job-name=prepare-geom
#SBATCH --nodelist=master
#SBATCH --ntasks-per-node=1
#SBATCH --time=48:00:00
#SBATCH --mem=80GB
#SBATCH --cpus-per-task=8
#SBATCH --partition=gpu
#SBATCH --output=./logs/%A_%x_out.log
#SBATCH --error=./logs/%A_%x_error.log
# GEOM-Drugs for training: MiDi pickles (slurm/data/download.sh) -> FlowMol format with the official
# recipe (utils/process_geom.py, every conformer, kekulized). Paths: configs/data_processing/geom.yaml.
#
#   sbatch slurm/data/prepare_geom.sh      # from the repo root, after slurm/data/download.sh
#
# Output in dataset.processed_data_dir, per split:
#   {split}_data_processed.pt, _n_atoms_histogram.pt, _marginal_dists.pt, _valencies_kekulized.json,
#   _smiles.pkl, _failure_counts.json
#   energy_dist.npz      MMFF energy histogram of 50,000 training conformers (reference for energy_js_div)
#   test_geometry_stats.pkl  test-split bond length / angle / torsion reference (Megalodon 3D metrics)
# val and test run first so a problem shows up before the 6.9 GB train split. Finished steps are skipped.

set -euo pipefail
: "${SLURM_JOB_ID:?}"
: "${SLURM_SUBMIT_DIR:?}"

cd "$SLURM_SUBMIT_DIR"

source /data9/dohoonkim/miniconda3/etc/profile.d/conda.sh
conda activate "${ENV_NAME:-flowmol_bw}"
export PYTHONPATH="$PWD:$PWD/tasknet${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1

CONFIG="configs/data_processing/geom.yaml"
read -r RAW OUT < <(python -u - "${CONFIG}" <<'PY'
import sys, yaml
d = yaml.safe_load(open(sys.argv[1]))['dataset']
print(d['raw_data_dir'].rstrip('/'), d['processed_data_dir'].rstrip('/'))
PY
)
echo "raw: ${RAW}  processed: ${OUT}"

for split in val test train; do
  [[ -s "${RAW}/${split}_data.pickle" ]] || { echo "ERROR: missing ${RAW}/${split}_data.pickle; run slurm/data/download.sh" >&2; exit 1; }
done
(cd "${RAW}" && sha256sum -c SHA256SUMS)

for split in val test train; do
  if [[ -f "${OUT}/${split}_data_processed.pt" ]]; then
    echo "skip ${split}: ${OUT}/${split}_data_processed.pt exists"
    continue
  fi
  echo "[${split}] start $(date)"
  python -u utils/process_geom.py "${RAW}/${split}_data.pickle" --config "${CONFIG}" \
    --n_cpus "${SLURM_CPUS_PER_TASK}"
  echo "[${split}] done $(date)"
done

# MMFF energy histogram of 50,000 random training conformers (reference for energy_js_div).
# build_energy_dist.py builds the data module, which needs a full training config.
if [[ ! -f "${OUT}/energy_dist.npz" ]]; then
  python -u evaluation/build_energy_dist.py --config configs/experiments/geom/flowmol/baseline.yaml \
    --n_mols 50000 --output "${OUT}/energy_dist.npz"
else
  echo "skip energy_dist: ${OUT}/energy_dist.npz exists"
fi

if [[ ! -f "${OUT}/test_geometry_stats.pkl" ]]; then
  # Megalodon 3D distributional metrics: bond length / angle / torsion reference of the test split.
  python -u evaluation/build_geometry_stats.py --config configs/experiments/geom/flowmol/baseline.yaml \
    --split test --output "${OUT}/test_geometry_stats.pkl"
else
  echo "skip geometry stats: ${OUT}/test_geometry_stats.pkl exists"
fi

# REOS / ring-system reference used by every evaluation. SampleAnalyzer reads it from the repo
# (data/geom_full_kekulized/, a fixed path in tasknet/flowmol/analysis/metrics.py), not from ${OUT}.
REOS="data/geom_full_kekulized/train_reos_ring_counts.pkl"
if [[ ! -s "${REOS}" ]]; then
  mkdir -p "$(dirname "${REOS}")"
  wget -nv -O "${REOS}" https://bits.csb.pitt.edu/files/FlowMol/data/train_reos_ring_counts.pkl
fi

ls -la "${OUT}"
cat "${OUT}"/*_failure_counts.json; echo
