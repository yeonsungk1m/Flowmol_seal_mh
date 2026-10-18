#!/usr/bin/env bash
#SBATCH --job-name=eval-qm9
#SBATCH --gres=gpu:1
#SBATCH --ntasks-per-node=1
#SBATCH --time=48:00:00
#SBATCH --exclude=master
#SBATCH --mem=80GB
#SBATCH --cpus-per-task=2
#SBATCH --partition=gpu
#SBATCH --output=./logs/%A_%x_out.log
#SBATCH --error=./logs/%A_%x_error.log
# Paper-style final eval of one finished training run (outputs/<train jobid>/):
#   sbatch slurm/qm9/evaluate.sh 272253
# Also called at the end of slurm/qm9/train.sh.
#
# val-best checkpoint -> 5000 molecules (task-net's own sampling steps), 5 subsets (mean and ci95):
#   data/best_5k.sdf, data/best_5k_metrics.{txt,pkl}   (energy_div needs <processed_data_dir>/energy_dist.npz, slurm/data/prepare_qm9.sh)
#   data/best_5k_mmff_relax.{txt,pkl}                  (MMFF stand-in for the paper's xTB relaxation)
#   test_metrics.csv                                   (both of the above in one row)

set -euo pipefail
: "${SLURM_JOB_ID:?}"
: "${SLURM_SUBMIT_DIR:?}"

cd "$SLURM_SUBMIT_DIR"

RUN_DIR="outputs/${1:?usage: slurm/qm9/evaluate.sh <train jobid>}"
# Megalodon runs need seal3ds_mol; FlowMol runs work in either env.
if grep -q "tasknet: megalodon" "${RUN_DIR}/config.yaml"; then DEFAULT_ENV=seal3ds_mol; else DEFAULT_ENV=flowmol_bw; fi
source /data9/dohoonkim/miniconda3/etc/profile.d/conda.sh
conda activate "${ENV_NAME:-${DEFAULT_ENV}}"
export PYTHONPATH="$PWD:$PWD/tasknet${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1

SEED="${SEED:-42}"
# Empty: the task-net's own sampling steps (FlowMol 250, Megalodon interpolant.timesteps).
N_TIMESTEPS="${N_TIMESTEPS:-}"

python -u evaluation/test.py --model_dir "${RUN_DIR}" --use_best \
  --n_mols 5000 --n_subsets 5 ${N_TIMESTEPS:+--n_timesteps "${N_TIMESTEPS}"} --max_batch_size 128 \
  --metrics --reos_raw --energy_div --seed "${SEED}" --output_file "${RUN_DIR}/data/best_5k.sdf"

python -u evaluation/fm3_evals/geometry/mmff_relax.py --sdf "${RUN_DIR}/data/best_5k.sdf" --n_subsets 5

# One-row summary of both evals -> outputs/{jobid}/test_metrics.csv
python -u - "${RUN_DIR}" <<'PY'
import pickle, sys
from pathlib import Path
import pandas as pd
run_dir = Path(sys.argv[1])
row = {}
for name in ('best_5k_metrics.pkl', 'best_5k_mmff_relax.pkl'):
    with open(run_dir / 'data' / name, 'rb') as f:
        row.update({k: float(v) for k, v in pickle.load(f).items()})
pd.DataFrame([row]).to_csv(run_dir / 'test_metrics.csv', index=False)
print(f'Wrote {run_dir / "test_metrics.csv"}')
PY
