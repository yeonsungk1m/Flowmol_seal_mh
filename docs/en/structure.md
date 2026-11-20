# Repository structure

## Layout

```
Flowmol_seal_mh/
├── train.py            # Entry point for every training run (task-net + optional loss-net)
├── configs/            # Run configs (YAML), composed with `includes:`
│   ├── data/qm9.yaml   #   data, per-epoch eval, checkpointing, wandb (shared)
│   ├── tasknet/        #   flowmol.yaml, mega_large.yaml, mega_quick.yaml (+ megalodon_base.yaml)
│   ├── lossnet/        #   none, seal_single, seal_multi, mh_const, mh_conf, multi_lossnet
│   ├── experiments/qm9/<tasknet>/<experiment>.yaml   # one file per run = data + tasknet + lossnet
│   ├── data_processing/geom.yaml  # GEOM preprocessing settings (slurm/data/prepare_geom.sh)
│   └── qm9_ctmc.yaml   #   older single-file FlowMol config, still usable
├── tasknet/            # Generative backbones (task-nets)
│   ├── flowmol/        #   SEAL host (models/flowmol.py) + FlowMol3; models/megalodon_tasknet.py plugs in Megalodon
│   └── megalodon/      #   Megalodon source (used through megalodon_tasknet.py)
├── lossnet/            # SEAL loss-nets and their losses (imported as lossnet.<module>)
│   ├── lossnet.py      #   build_loss_net: picks the architecture and trunk
│   ├── linear.py       #   architecture=linear
│   ├── graphormer.py   #   architecture=graphormer
│   ├── gvpgnn.py       #   architecture=gvpgnn (+ independent / branched multihead trunks)
│   ├── features.py     #   topology selection, padding, fake-atom mask
│   ├── loss.py         #   scalar and multihead regression / margin losses
│   ├── head_confidence.py  # per-head confidence and weights (EMA / Hedge)
│   ├── margin/         #   training targets: RMSE, MMFF excess, geometry terms, delta mixing
│   └── negative/       #   negative-pose samplers (interpolation, noise, top-k, Langevin)
├── evaluation/         # Sampling and metrics
│   ├── test.py         #   sample N molecules from a checkpoint and score them
│   ├── check_tasknet_interface.py  # CPU check that a task-net matches the host interface
│   ├── build_energy_dist.py  # training-set MMFF energy histogram (for energy_js_div)
│   ├── fm3_evals/      #   FlowMol3 paper evaluation scripts
│   └── posthoc/        #   test-time GBI and loss-net analysis
├── utils/              # Data preparation (process_qm9.py, process_geom.py; run via slurm/data/)
├── slurm/              # Slurm scripts
│   ├── data/           #   Data download and preprocessing: download, prepare_qm9, prepare_geom
│   ├── qm9/            #   QM9 pipeline: train, evaluate, submit_all, recipes
│   └── posthoc/        #   GBI / loss-net analysis jobs
├── setup/              # Environments: build_env_pro6000.sh (flowmol_bw), build_env_seal3ds_mol.sh (seal3ds_mol)
├── etc/                # Images, notebook example, older guides
├── docs/               # This documentation
├── data/               # Processed datasets (git-ignored)
├── logs/               # Slurm logs (git-ignored)
└── outputs/            # One folder per job (git-ignored)
```

`tasknet/` must be on `PYTHONPATH` because packages are imported by their own name
(`import flowmol`). The Slurm scripts export `PYTHONPATH="$PWD:$PWD/tasknet"`; the Megalodon
adapter adds `tasknet/megalodon/src` itself. To run by hand from the repo root:

```bash
export PYTHONPATH="$PWD:$PWD/tasknet"
python train.py --config configs/experiments/qm9/flowmol/mh_const.yaml --set training.trainer_args.max_epochs=5
```

## Environments

| Env | Build | Runs |
|-----|-------|------|
| `flowmol_bw` | `setup/build_env_pro6000.sh` | FlowMol experiments |
| `seal3ds_mol` | `setup/build_env_seal3ds_mol.sh` | FlowMol and Megalodon (adds `torch_geometric`, `omegaconf`) |

`slurm/qm9/train.sh` picks `seal3ds_mol` for `experiments/qm9/mega*` configs and `flowmol_bw`
otherwise; set `ENV_NAME=...` to force one.

## Where things go

| What | Where | Notes |
|------|-------|-------|
| New task-net | `tasknet/<name>/` + an adapter like `tasknet/flowmol/models/megalodon_tasknet.py` | The adapter implements `forward_train`, `predict_x`, `sample_graph` |
| New loss-net architecture | `lossnet/<name>.py` + a branch in `lossnet/lossnet.py:build_loss_net` | Pick a short key for `seal_config.architecture` |
| New training target / loss | `lossnet/margin/` or `lossnet/loss.py` | |
| New metric or eval script | `evaluation/` | |
| New experiment | `configs/experiments/<dataset>/<tasknet>/<name>.yaml` | `includes:` a data, tasknet and lossnet file, then override |
| New config piece | `configs/{data,tasknet,lossnet}/<name>.yaml` | |
| New Slurm script | `slurm/<area>/<what_it_does>.sh` | `.sh`, header from an existing script |
| Data prep | `utils/` | |

Naming: lowercase `snake_case` that says what the file does. Do not add `_final`,
`_new`, `_v2` suffixes; tell runs apart by job ID and config.

## Outputs and logs

Each Slurm job writes to its own folder, named by the job ID:

```
outputs/<jobid>/
├── config.yaml              # merged config (includes + overrides). First line: tasknet, experiment file, overrides
├── configs/                 # the pieces it was built from, one file each:
│   ├── experiment.yaml      #   the experiment file as written
│   ├── data.yaml            #   each included piece, with that piece's own includes resolved
│   ├── tasknet.yaml
│   └── lossnet.yaml
├── checkpoints/
│   ├── last.ckpt            # last epoch
│   └── best.ckpt            # best epoch under checkpointing.monitor / mode
├── val_metrics.csv          # one row per validation; is_best: set a new best then
├── conf_probe.csv           # Hedge / EMA runs only: one row per head-weight probe
├── plots/hedge.png          #   per epoch: probe accuracy c_k, task-net and loss-net head weights
├── data/                    # generated molecules (final eval)
│   ├── best_5k.sdf          #   5000 molecules from best.ckpt
│   ├── best_5k_metrics.{txt,pkl}
│   ├── best_5k_xtb_{opt,init}.sdf   #   xTB-optimized / matching initial molecules
│   └── best_5k_xtb_relax.{txt,pkl}
└── test_metrics.csv         # final metrics in one row
```

Outside Slurm (no `SLURM_JOB_ID`) the folder is `outputs/<run name>_<wandb id>/`.

| Path | Contents |
|------|----------|
| `logs/<jobid>_<job name>_out.log` / `_error.log` | stdout / stderr of the job |
| `outputs/wandb/` | Local wandb files; runs sync to `SEAL-multi_head/flowmol` |

## Git

`.gitignore` excludes `data/`, `logs/` and the contents of `outputs/`. `configs/`,
`slurm/` and `docs/` are tracked, so the config and scripts behind a run can be committed.
