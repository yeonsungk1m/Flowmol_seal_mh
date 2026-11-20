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
#   TOPK=3 sbatch slurm/qm9/evaluate.sh 272253     # the run must have kept 3 (TOPK=3 at training)
#   COND_SPLIT=val sbatch slurm/qm9/evaluate.sh 285xxx  # conditional run: which split provides the molecules
# Also called at the end of slurm/qm9/train.sh (TOPK is passed through).
#
# Each of the best TOPK checkpoints (default 1), ranked by checkpointing.monitor / mode
# -> 5000 molecules (task-net's own sampling steps), 5 subsets (mean and ci95):
#   data/best_5k* (rank 1), data/top2_5k*, data/top3_5k*, ...: .sdf, _metrics.{txt,pkl}
#     (energy_div needs <processed_data_dir>/energy_dist.npz, slurm/data/prepare_qm9.sh)
#   test_metrics.csv: one row per checkpoint (rank, checkpoint, monitor_score, metrics)
# Then submits the GFN2-xTB relaxation (paper dE_relax / Relax RMSD; CPU jobs on master,
# slurm/posthoc/submit_xtb_relax.sh). Its merge job adds med_energy_gain, med_rmsd, ... to test_metrics.csv.
#   XTB=0: skip the xTB submission.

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
TOPK="${TOPK:-1}"

# A run trained with mol_fm.cond_feats generates for given molecules, so it is evaluated on a data
# split (COND_SPLIT, default test) and additionally reports RMSD to each reference conformer.
COND_ARGS=()
if python -c "
import sys, yaml
cfg = yaml.safe_load(open('${RUN_DIR}/config.yaml'))
sys.exit(0 if (cfg.get('mol_fm') or {}).get('cond_feats') else 1)
"; then
  COND_ARGS=(--cond_split "${COND_SPLIT:-test}")
  echo "# conditional run: sampling for molecules from the ${COND_SPLIT:-test} split"
fi

# "rank path score" for the best TOPK checkpoints, from the checkpoint callback state in last.ckpt.
mapfile -t RANKED < <(python -u - "${RUN_DIR}" "${TOPK}" <<'PY'
import sys
from pathlib import Path
import torch, yaml
run, k = Path(sys.argv[1]), int(sys.argv[2])
mode = yaml.safe_load(open(run / 'config.yaml'))['checkpointing'].get('mode', 'min')
state = torch.load(run / 'checkpoints' / 'last.ckpt', map_location='cpu', weights_only=False)
best = next((cb['best_k_models'] for cb in state.get('callbacks', {}).values()
             if isinstance(cb, dict) and cb.get('best_k_models')), {})
ranked = sorted(((float(v), run / 'checkpoints' / Path(p).name) for p, v in best.items()),
                key=lambda item: item[0], reverse=(mode == 'max'))
for rank, (score, path) in enumerate([r for r in ranked if r[1].exists()][:k], 1):
    print(rank, path, score)
PY
)
if [[ ${#RANKED[@]} -eq 0 ]]; then
  echo "ERROR: no ranked checkpoint recorded in ${RUN_DIR}/checkpoints/last.ckpt" >&2
  exit 1
fi

STEMS=()
for line in "${RANKED[@]}"; do
  read -r RANK CKPT SCORE <<< "${line}"
  # rank 1 keeps the usual names (best_5k*); the others are top2_5k*, top3_5k*, ...
  if [[ "${RANK}" == "1" ]]; then STEM=best_5k; else STEM="top${RANK}_5k"; fi
  STEMS+=("${RANK}:${STEM}:$(basename "${CKPT}"):${SCORE}")
  echo "# rank ${RANK}: ${CKPT} (monitored score ${SCORE}) -> data/${STEM}*"
  python -u evaluation/test.py --checkpoint "${CKPT}" \
    --n_mols 5000 --n_subsets 5 ${N_TIMESTEPS:+--n_timesteps "${N_TIMESTEPS}"} --max_batch_size 128 \
    --metrics --reos_raw --energy_div --seed "${SEED}" --output_file "${RUN_DIR}/data/${STEM}.sdf" \
    "${COND_ARGS[@]+"${COND_ARGS[@]}"}"
done

# One row per evaluated checkpoint -> outputs/{jobid}/test_metrics.csv
python -u - "${RUN_DIR}" "${STEMS[@]}" <<'PY'
import pickle, sys
from pathlib import Path
import pandas as pd
run_dir = Path(sys.argv[1])
rows = []
for item in sys.argv[2:]:
    rank, stem, ckpt, score = item.split(':')
    row = {'rank': int(rank), 'checkpoint': ckpt, 'monitor_score': float(score)}
    with open(run_dir / 'data' / f'{stem}_metrics.pkl', 'rb') as f:
        row.update({k: float(v) for k, v in pickle.load(f).items()})
    rows.append(row)
pd.DataFrame(rows).to_csv(run_dir / 'test_metrics.csv', index=False)
print(f'Wrote {run_dir / "test_metrics.csv"} ({len(rows)} checkpoints)')
PY

# GFN2-xTB relaxation of every evaluated checkpoint's samples (hours of CPU time, so separate jobs).
if [[ "${XTB:-1}" == "1" ]]; then
  XTB_RUNS="$(for item in "${STEMS[@]}"; do IFS=: read -r _ STEM _ <<< "${item}"; printf '%s:%s ' "${1}" "${STEM}"; done)"
  RUNS="${XTB_RUNS% }" bash slurm/posthoc/submit_xtb_relax.sh \
    || echo "WARNING: xTB submission failed; submit it by hand: RUNS=\"${XTB_RUNS% }\" bash slurm/posthoc/submit_xtb_relax.sh"
fi
