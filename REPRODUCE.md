# Reproducing FlowMol + SEAL experiments

This fork adds SEAL (loss-net / margin) training on top of [FlowMol3](https://github.com/Dunni3/FlowMol).
Follow these steps to match the experiment setup used here.

## 1. Environment (`flowmol_bw`)

All SEAL experiments run in the `flowmol_bw` env (PyTorch 2.7.1 + CUDA 12.8). It supports Ampere, Ada, Hopper and
Blackwell GPUs (sm_80/86/89/90/100/120, e.g. A6000, RTX 4090, RTX PRO 6000).

```bash
bash setup/build_env_pro6000.sh                          # -> $(conda info --base)/envs/flowmol_bw
conda activate flowmol_bw
# ENV_PREFIX=/path/to/env bash setup/build_env_pro6000.sh && conda activate /path/to/env
```

Requirements: Linux x86_64, conda (or mamba), internet access (conda-forge, PyTorch / DGL wheel indexes, PyPI), and an
NVIDIA driver for CUDA 12 (>= 570 on Blackwell GPUs). The build itself needs no GPU, but compiling `torch_scatter` takes a
while and uses `MAX_JOBS=16` CPU cores by default, so run it inside a CPU job rather than on a login node.
The repo is installed in editable mode (`pip install -e`), so the env is tied to the clone location.

| Package | Version |
|---------|---------|
| Python | 3.11.16 |
| PyTorch | 2.7.1 + CUDA 12.8 |
| DGL | 2.4.0+cu124 |
| torch_scatter | 2.1.2 (built from source) |
| pytorch-lightning | 2.1.3 |
| RDKit | 2025.3.2 |

Every package version is pinned in [`setup/flowmol_bw.lock.txt`](setup/flowmol_bw.lock.txt); the script fails if the
installed env differs from it, and ends with `all N packages match the lock file` / `flowmol import ok` on success.
`torch_scatter` is compiled for sm_80/86/89/90/100/120 with a CUDA 12.8 compiler and gcc 13
that the script installs into a temporary conda env (deleted afterwards). To reuse an existing CUDA 12.8 toolkit instead,
pass `CUDA_TOOLKIT=/path/to/cuda`.

The train/eval shell scripts activate `flowmol_bw` through `setup/common_env.sh`; set `FLOWMOL_ENV` to use a
different env name or prefix.

## 2. Data (GEOM-Drugs, kekulized)

Raw data is **not** in git (see `.gitignore`). Download and process:

```bash
# raw GEOM pickles (MiDi / FlowMol hosting)
wget -r -np -nH --cut-dirs=2 --reject "index.html*" -P data/ \
  https://bits.csb.pitt.edu/files/geom_raw/

python utils/process_geom.py data/geom_raw/train_data.pickle --config=configs/flowmol3.yml
python utils/process_geom.py data/geom_raw/test_data.pickle  --config=configs/flowmol3.yml
python utils/process_geom.py data/geom_raw/val_data.pickle   --config=configs/flowmol3.yml
```

Processed root expected by config: `data/geom_full_kekulized/`.

Optional (for energy JS divergence in eval):

```bash
python evaluation/build_energy_dist.py --config configs/flowmol3.yml \
  --n_mols 50000 --output data/geom_full_kekulized/energy_dist.npz
```

## 3. Config

Canonical experiment config: [`configs/flowmol3.yml`](configs/flowmol3.yml).

Important defaults used in SEAL runs:

- **Trainer**: 4 GPUs, DDP (`ddp_find_unused_parameters_true`), `batch_size=12`, `max_epochs=20`
- **Dataset**: `geom_full_kekulized`, CTMC parameterization
- **SEAL** (`mol_fm.seal_config`): `type` (baseline / static / dynamic), `head_mode` (single / multi) and the
  `lossnet` / `margin` / `negative` / `confidence` groups. [`configs/qm9/seal.yml`](configs/qm9/seal.yml) and
  [`configs/qm9/seal-mh.yml`](configs/qm9/seal-mh.yml) list every key; `--seal_*` flags override single entries.
  `val_total_loss` (the checkpoint monitor) is the flow loss plus the weighted loss-net energy.
- **Seed**: `42` (scripts)

W&B: leave `entity` empty in YAML (uses logged-in account). Override with env vars:

```bash
export WANDB_PROJECT=flowmol
export WANDB_ENTITY=your-entity   # optional
wandb login                        # or export WANDB_API_KEY=...
```

Disable logging: `NO_LOGGING=1` or `WANDB_MODE=disabled`.

## 4. Training

4-GPU baseline (no SEAL loss-net):

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 bash slurm/train_baseline_4gpu.sh
# NAME=my_run SEED=42 NO_LOGGING=1 bash slurm/train_baseline_4gpu.sh
```

4-GPU SEAL-dynamic:

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 bash slurm/train_dynamic_4gpu.sh
# BACKBONE=gvpgnn HEAD_MODE=multi ENERGY_WEIGHT=1e-3 bash slurm/train_dynamic_4gpu.sh
```

Checkpoints land under `runs/runs_fm3/<run_name>_<wandb_id>/` (gitignored).

QM9 (Slurm): create `logs/`, build `data/flowmol_qm9` once with `sbatch slurm/qm9/prepare_data.sh`
(`VALENCIES_ONLY=1` adds just the valency table to an existing directory), then submit from the repo root. Each job trains, then scores the val-best checkpoint with
`evaluation/evaluate_paper.py` (needs `stats/`, not in git); outputs go to `outputs/<job_id>/`.
Validation runs at the end of each epoch; its means are printed to `logs/<job_id>_out.log` and
appended to `outputs/<job_id>/<run>/val_metrics.csv`; the epoch that improves `val_total_loss` is marked
(`<- best` in the log, `best=1` in the CSV) and saved as `checkpoints/best.ckpt` next to `last.ckpt`.
After validation, `mols_to_sample` molecules are generated every `sample_interval` epochs; their validity /
stability / PoseBusters summary is printed as `[sample]` and saved to `<run>/sample_metrics.csv`.
The progress bar shows the total / FM / energy loss.
One GPU trains without DDP. If a job looks stuck, `scancel --signal=USR2 <job_id>` dumps every
thread's stack to `logs/<job_id>_error.log` without stopping it.

```bash
sbatch slurm/qm9/baseline.sh
sbatch slurm/qm9/seal.sh --seal_backbone gvpgnn          # extra args go to train.py
sbatch --gres=gpu:4 --ntasks-per-node=4 slurm/qm9/seal_mh.sh   # 4-GPU DDP
sbatch slurm/qm9/evaluate.sh <train_job_id> ...           # re-evaluate finished jobs
```

## 5. Evaluation

```bash
# GPU distribution metrics (5k mols, paper-style)
MODEL_DIR=runs/runs_fm3/<your_run> bash slurm/eval_gpu.sh

# Quick CPU smoke eval
MODEL_DIR=runs/runs_fm3/<your_run> N_MOLS=100 bash slurm/eval_cpu.sh
```

Or directly:

```bash
python evaluation/test.py --model_dir=runs/runs_fm3/<your_run> --use_best \
  --n_mols=5000 --n_timesteps=250 --metrics --output_file=samples.sdf
```

## 6. SEAL-related source

| Path | Role |
|------|------|
| `lossnet/lossnet.py` | Loss-net = shared features → backbone → one MLP per head |
| `lossnet/{linear,gvpgnn,graphormer}.py` | Loss-net backbones |
| `lossnet/features.py` | Early-fusion inputs (noisy state, t, candidate) |
| `lossnet/loss.py`, `lossnet/head_confidence.py` | Loss-net objectives, multi-head confidence weights |
| `lossnet/margin/`, `lossnet/negative/` | Margin Δ definitions, negative samplers |
| `tasknet/flowmol/models/flowmol.py` | SEAL training hooks |
| `train.py` / `evaluation/test.py` | CLI for SEAL flags & eval |
| `setup/common_env.sh` | Shared conda/wandb helpers |

## Hardware note

Reported scripts assume **4 GPUs**. For fewer GPUs, set e.g. `DEVICES=1` / edit `configs/flowmol3.yml` `training.trainer_args.devices` and raise `accumulate_grad_batches` if you need a similar effective batch size.
