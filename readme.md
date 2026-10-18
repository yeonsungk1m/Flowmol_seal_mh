# SEAL-3DS-molecule

SEAL loss-nets for 3D molecule generation. A generative **task-net** (FlowMol3 or Megalodon)
is trained together with a **loss-net** that scores a generated 3D pose against the gold
pose; the loss-net's energy is added to the task-net loss. Experiments cover a single
geometric target (RMSD), several targets merged into one, and multi-head loss-nets with one
energy per target (constant or confidence-based head weights).

Datasets: QM9 and GEOM-Drugs, both downloaded and processed exactly as the official FlowMol
repository does.

## Quick start

All commands run from the repository root on the Slurm cluster; jobs write logs to `logs/`
and results to `outputs/<jobid>/`.

**1. Environment**

```bash
bash setup/build_env_seal3ds_mol.sh   # seal3ds_mol: FlowMol and Megalodon
bash setup/build_env_pro6000.sh       # flowmol_bw:  FlowMol only (same packages minus torch_geometric, omegaconf)
```

Both are PyTorch 2.7.1 + CUDA 12.8, pinned by `setup/flowmol_bw.lock.txt` (`seal3ds_mol` takes
wandb 0.30 instead of the pinned one).
Slurm scripts use `seal3ds_mol` for Megalodon configs and `flowmol_bw` otherwise; set
`ENV_NAME=...` to choose.

**2. Data** (raw and processed files live in `/data/bioai/data_kdh/molecule/`)

```bash
sbatch slurm/data/download.sh         # QM9 (gdb9) and GEOM-Drugs (MiDi pickles)
sbatch slurm/data/prepare_qm9.sh      # -> qm9_flowmol/
sbatch slurm/data/prepare_geom.sh     # -> geom_flowmol/
```

**3. Train** (the final evaluation runs at the end of each job)

```bash
bash slurm/qm9/submit_all.sh flowmol             # the six QM9 experiments with FlowMol3
sbatch slurm/qm9/train.sh mega_large/mh_conf     # one QM9 experiment with Megalodon
sbatch slurm/geom/train.sh flowmol/baseline      # GEOM-Drugs, 4 GPUs
```

| Experiment | Loss-net |
|------------|----------|
| `baseline` | none (task-net loss only) |
| `seal_single` | one energy, target = RMSD |
| `seal_multi` | one energy, target = RMSD + bond + dihedral terms merged |
| `mh_const` | one head per target, shared encoder, fixed head weights |
| `mh_conf` | as `mh_const`, head weights from Hedge confidence |
| `multi_lossnet` | one encoder per target |

**4. Evaluate again** (5000 molecules from the val-best checkpoint)

```bash
sbatch slurm/qm9/evaluate.sh <train jobid>
```

## Layout

```
configs/      experiment configs, composed from data/ + tasknet/ + lossnet/ pieces
tasknet/      generative models: flowmol/ (FlowMol3 + the SEAL training loop), megalodon/
lossnet/      loss-net architectures, losses, margins, negative samplers
evaluation/   sampling + metrics (test.py), FlowMol3 paper evaluation, post-hoc analysis
utils/        dataset processing (process_qm9.py, process_geom.py)
slurm/        job scripts: data/, qm9/, geom/, posthoc/
setup/        environment builds
train.py      entry point for every training run
```

## Documentation

[docs/](docs/README.md) ([English](docs/en/README.md) · [한국어](docs/ko/README.md)):
directory layout, conventions, every config option, and the experiment guide (data,
experiments, evaluation, output files and metrics).

## Built on

- **FlowMol3**, [Dunni3/FlowMol](https://github.com/Dunni3/FlowMol): task-net, data processing
  and evaluation. Dunn, I. & Koes, D. R. FlowMol3: Flow Matching for 3D De Novo Small-Molecule
  Generation. [arXiv:2508.12629](https://doi.org/10.48550/arXiv.2508.12629) (2025).
- **Megalodon**, [NVIDIA-BioNeMo/megalodon](https://github.com/NVIDIA-BioNeMo/megalodon)
  (vendored in `tasknet/megalodon/`, see [tasknet/README.md](tasknet/README.md)).
  [arXiv:2505.18392](https://arxiv.org/abs/2505.18392) (2025).
- **GEOM-Drugs** split files from [MiDi](https://github.com/cvignac/MiDi).

See [LICENSE](LICENSE) and `tasknet/megalodon/LICENSE/`.
