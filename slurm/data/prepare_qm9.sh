#!/usr/bin/env bash
#SBATCH --job-name=prepare-qm9
#SBATCH --nodelist=master
#SBATCH --ntasks-per-node=1
#SBATCH --time=48:00:00
#SBATCH --mem=80GB
#SBATCH --cpus-per-task=2
#SBATCH --partition=gpu
#SBATCH --output=./logs/%A_%x_out.log
#SBATCH --error=./logs/%A_%x_error.log
# QM9 for training: gdb9 (slurm/data/download.sh) -> FlowMol format, as the official FlowMol code does it
# (utils/process_qm9.py: shuffle with random_state=42, 100k train / rest val / 10% test, drop
# uncharacterized and unsanitizable molecules). Paths come from configs/data/qm9.yaml.
#
#   sbatch slurm/data/prepare_qm9.sh      # from the repo root, after slurm/data/download.sh
#
# Output in dataset.processed_data_dir:
#   {train,val,test}_data_processed.pt, *_n_atoms_histogram.pt, *_marginal_dists.pt,
#   *_valencies_kekulized.json, *_smiles.pkl, *_failure_counts.json
#   energy_dist.npz      MMFF energy histogram of every training molecule (reference for energy_js_div)
#   test_geometry_stats.pkl  test-split bond length / angle / torsion reference (Megalodon 3D metrics)
# Steps whose output already exists are skipped.

set -euo pipefail
: "${SLURM_JOB_ID:?}"
: "${SLURM_SUBMIT_DIR:?}"

cd "$SLURM_SUBMIT_DIR"

source /data9/dohoonkim/miniconda3/etc/profile.d/conda.sh
conda activate "${ENV_NAME:-flowmol_bw}"
export PYTHONPATH="$PWD:$PWD/tasknet${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1

DATA_CONFIG="configs/data/qm9.yaml"
# build_energy_dist.py builds the data module, which needs a full training config.
TRAIN_CONFIG="configs/experiments/qm9/flowmol/baseline.yaml"
read -r RAW OUT < <(python -u - "${DATA_CONFIG}" <<'PY'
import sys, yaml
d = yaml.safe_load(open(sys.argv[1]))['dataset']
print(d['raw_data_dir'].rstrip('/'), d['processed_data_dir'].rstrip('/'))
PY
)
echo "raw: ${RAW}  processed: ${OUT}"

for f in gdb9.sdf gdb9.sdf.csv uncharacterized.txt; do
  [[ -s "${RAW}/${f}" ]] || { echo "ERROR: missing ${RAW}/${f}; run slurm/data/download.sh" >&2; exit 1; }
done

if [[ ! -f "${OUT}/train_data_processed.pt" ]]; then
  python -u utils/process_qm9.py --config "${DATA_CONFIG}" --n_cpus 1
else
  echo "skip processing: ${OUT}/train_data_processed.pt exists"
fi
# Older outputs (official process_qm9.py) name it train_data_valencies.json.
if [[ ! -f "${OUT}/train_data_valencies_kekulized.json" ]]; then
  cp "${OUT}/train_data_valencies.json" "${OUT}/train_data_valencies_kekulized.json"
fi

if [[ ! -f "${OUT}/energy_dist.npz" ]]; then
  # --n_mols above the train size uses every training molecule.
  python -u evaluation/build_energy_dist.py --config "${TRAIN_CONFIG}" --n_mols 1000000 \
    --output "${OUT}/energy_dist.npz"
else
  echo "skip energy_dist: ${OUT}/energy_dist.npz exists"
fi

if [[ ! -f "${OUT}/test_geometry_stats.pkl" ]]; then
  # Megalodon 3D distributional metrics: bond length / angle / torsion reference of the test split.
  python -u evaluation/build_geometry_stats.py --config "${TRAIN_CONFIG}" --split test --output "${OUT}/test_geometry_stats.pkl"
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
