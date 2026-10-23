#!/usr/bin/env bash
#SBATCH --job-name=download-molecule-data
#SBATCH --nodelist=master
#SBATCH --ntasks-per-node=1
#SBATCH --time=48:00:00
#SBATCH --mem=80GB
#SBATCH --cpus-per-task=1
#SBATCH --partition=gpu
#SBATCH --output=./logs/%A_%x_out.log
#SBATCH --error=./logs/%A_%x_error.log
# Raw QM9 and GEOM-Drugs, from the same sources the official FlowMol repo uses:
#   QM9  (FlowMol/qm9_guide.md): deepchem qm9.zip -> gdb9.sdf, gdb9.sdf.csv; figshare -> uncharacterized.txt
#   GEOM (FlowMol/readme.md):    bits.csb.pitt.edu/files/geom_raw/{train,val,test}_data.pickle (MiDi files)
# geom_raw/checkpoints/ (two MiDi model checkpoints) is not data and is skipped.
#
#   sbatch slurm/data/download.sh      # from the repo root; next: slurm/data/prepare_{qm9,geom}.sh
#
# Output (= dataset.raw_data_dir in configs/data/qm9.yaml and configs/data_processing/geom.yaml):
#   ${OUT}/qm9_raw/{gdb9.sdf, gdb9.sdf.csv, uncharacterized.txt, SHA256SUMS}
#   ${OUT}/geom_raw/{train,val,test}_data.pickle, SHA256SUMS
# Files already complete are skipped; partial GEOM pickles are resumed.

set -euo pipefail
: "${SLURM_JOB_ID:?}"
: "${SLURM_SUBMIT_DIR:?}"

cd "$SLURM_SUBMIT_DIR"

source /data9/dohoonkim/miniconda3/etc/profile.d/conda.sh
conda activate "${ENV_NAME:-flowmol_bw}"

OUT="${OUT:-/data/bioai/data_kdh/molecule}"
QM9_DIR="${OUT}/qm9_raw"
GEOM_DIR="${OUT}/geom_raw"
QM9_ZIP_URL="https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/molnet_publish/qm9.zip"
QM9_BAD_URL="https://ndownloader.figshare.com/files/3195404"
GEOM_URL="https://bits.csb.pitt.edu/files/geom_raw"
mkdir -p "${QM9_DIR}" "${GEOM_DIR}"

# Bytes the server reports for URL (after redirects); empty if it does not say.
remote_size() {
  curl -sIL "$1" | tr -d '\r' | awk 'tolower($1) == "content-length:" {n = $2} END {print n}'
}

echo "[qm9] -> ${QM9_DIR}"
if [[ ! -s "${QM9_DIR}/gdb9.sdf" || ! -s "${QM9_DIR}/gdb9.sdf.csv" ]]; then
  wget -nv -O "${QM9_DIR}/qm9.zip" "${QM9_ZIP_URL}"
  unzip -o "${QM9_DIR}/qm9.zip" -d "${QM9_DIR}"
  rm "${QM9_DIR}/qm9.zip"
fi
if [[ ! -s "${QM9_DIR}/uncharacterized.txt" ]]; then
  wget -nv -O "${QM9_DIR}/uncharacterized.txt" "${QM9_BAD_URL}"
fi

for split in train val test; do
  f="${GEOM_DIR}/${split}_data.pickle"
  want="$(remote_size "${GEOM_URL}/${split}_data.pickle")"
  echo "[geom] ${split}: server ${want:-?} bytes"
  wget -nv -c -O "${f}" "${GEOM_URL}/${split}_data.pickle"
  have="$(stat -c %s "${f}")"
  if [[ -n "${want}" && "${have}" != "${want}" ]]; then
    echo "ERROR: ${f} is ${have} bytes, server says ${want}" >&2
    exit 1
  fi
done

(cd "${QM9_DIR}" && sha256sum gdb9.sdf gdb9.sdf.csv uncharacterized.txt > SHA256SUMS)
(cd "${GEOM_DIR}" && sha256sum train_data.pickle val_data.pickle test_data.pickle > SHA256SUMS)
ls -la "${QM9_DIR}" "${GEOM_DIR}"
cat "${QM9_DIR}/SHA256SUMS" "${GEOM_DIR}/SHA256SUMS"
