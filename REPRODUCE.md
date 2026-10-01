# Reproducing FlowMol + SEAL experiments

This fork adds SEAL (loss-net / margin) training on top of [FlowMol3](https://github.com/Dunni3/FlowMol).
Follow these steps to match the experiment setup used here.

## 1. Environment

Requires **Linux + NVIDIA GPU** with CUDA 12.1-compatible drivers.

```bash
mamba env create -f environment.yml   # or: conda env create -f environment.yml
mamba activate flowmol
pip install -e ./
```

Pinned stack (from `environment.yml` / working `flowmol` env):

| Package | Version |
|---------|---------|
| Python | 3.10 |
| PyTorch | 2.2.0 + CUDA 12.1 |
| DGL | 2.0.0+cu121 |
| pytorch-lightning | 2.1.3 |
| RDKit | 2025.3.x (pip in env file) |
| wandb | 0.16.2 |

Alternative stepwise install (same pins): `bash build_env.sh` inside an empty conda env named `flowmol`.

### Blackwell / CUDA 12.8 env (`flowmol_bw`, used for the SEAL runs)

The `flowmol` env above has no kernels for Blackwell GPUs (e.g. RTX PRO 6000, sm_120).
The SEAL experiments were run in `flowmol_bw`, built with:

```bash
bash scripts/build_env_pro6000.sh                          # -> $(conda info --base)/envs/flowmol_bw
# ENV_PREFIX=/path/to/env bash scripts/build_env_pro6000.sh
```

Requirements: Linux x86_64, conda, an NVIDIA driver for CUDA 12 (>= 570 on Blackwell GPUs).

| Package | Version |
|---------|---------|
| Python | 3.11.16 |
| PyTorch | 2.7.1 + CUDA 12.8 |
| DGL | 2.4.0+cu124 |
| torch_scatter | 2.1.2 (built from source) |
| pytorch-lightning | 2.1.3 |
| RDKit | 2025.3.2 |

Every package version is pinned in [`scripts/flowmol_bw.lock.txt`](scripts/flowmol_bw.lock.txt); the script fails if the
installed env differs from it. `torch_scatter` is compiled for sm_80/86/89/90/100/120 with a CUDA 12.8 compiler and gcc 13
that the script installs into a temporary conda env (deleted afterwards). To reuse an existing CUDA 12.8 toolkit instead,
pass `CUDA_TOOLKIT=/path/to/cuda`.

## 2. Data (GEOM-Drugs, kekulized)

Raw data is **not** in git (see `.gitignore`). Download and process:

```bash
# raw GEOM pickles (MiDi / FlowMol hosting)
wget -r -np -nH --cut-dirs=2 --reject "index.html*" -P data/ \
  https://bits.csb.pitt.edu/files/geom_raw/

python process_geom.py data/geom_raw/train_data.pickle --config=configs/flowmol3.yml
python process_geom.py data/geom_raw/test_data.pickle  --config=configs/flowmol3.yml
python process_geom.py data/geom_raw/val_data.pickle   --config=configs/flowmol3.yml
```

Processed root expected by config: `data/geom_full_kekulized/`.

Optional (for energy JS divergence in eval):

```bash
python build_energy_dist.py --config configs/flowmol3.yml \
  --n_mols 50000 --output data/geom_full_kekulized/energy_dist.npz
```

## 3. Config

Canonical experiment config: [`configs/flowmol3.yml`](configs/flowmol3.yml).

Important defaults used in SEAL runs:

- **Trainer**: 4 GPUs, DDP (`ddp_find_unused_parameters_true`), `batch_size=12`, `max_epochs=20`
- **Dataset**: `geom_full_kekulized`, CTMC parameterization
- **SEAL** (`mol_fm.seal_config`): `architecture=denoiser`, `input_mode=coords_plus_gt_ace`, `energy_weight=1e-3`, `lr_loss=1e-4`, margin RMSE, etc.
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
CUDA_VISIBLE_DEVICES=0,1,2,3 bash train_baseline_4gpu.sh
# NAME=my_run SEED=42 NO_LOGGING=1 bash train_baseline_4gpu.sh
```

4-GPU SEAL-dynamic:

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 bash train_dynamic_4gpu.sh
# ARCH=denoiser INPUT_MODE=coords_plus_gt_ace ENERGY_WEIGHT=1e-3 bash train_dynamic_4gpu.sh
```

Checkpoints land under `runs/runs_fm3/<run_name>_<wandb_id>/` (gitignored).

## 5. Evaluation

```bash
# GPU distribution metrics (5k mols, paper-style)
MODEL_DIR=runs/runs_fm3/<your_run> bash eval_gpu.sh

# Quick CPU smoke eval
MODEL_DIR=runs/runs_fm3/<your_run> N_MOLS=100 bash eval_cpu.sh
```

Or directly:

```bash
python test.py --model_dir=runs/runs_fm3/<your_run> --use_best \
  --n_mols=5000 --n_timesteps=250 --metrics --output_file=samples.sdf
```

## 6. SEAL-related source

| Path | Role |
|------|------|
| `flowmol/models/loss_net.py` | Loss-net architectures |
| `flowmol/models/ff_margin.py` | Margin / FF helpers |
| `flowmol/models/flowmol.py` | SEAL training hooks |
| `train.py` / `test.py` | CLI for SEAL flags & eval |
| `scripts/common_env.sh` | Shared conda/wandb helpers |

## Hardware note

Reported scripts assume **4 GPUs**. For fewer GPUs, set e.g. `DEVICES=1` / edit `configs/flowmol3.yml` `training.trainer_args.devices` and raise `accumulate_grad_batches` if you need a similar effective batch size.
