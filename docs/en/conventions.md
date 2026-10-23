# Conventions

Rules that keep the repository in its current shape. Follow them when adding code,
configs or experiments, and do not work around them.

## The model in one paragraph

A **task-net** (generator: FlowMol or Megalodon) is trained together with a **loss-net**
(SEAL energy model). The **host** `tasknet/flowmol/models/flowmol.py` (`FlowMol`
LightningModule) owns the data, the SEAL training loop, the loss-net, logging and
evaluation. A task-net plugs into the host through a fixed interface, so swapping it does not
change data, loss-net inputs, the training loop or the metrics.

## Experiments

- **One run = one file** in `configs/experiments/<dataset>/<tasknet>/<experiment>.yaml`.
  It only lists `includes:` (a `data/`, a `tasknet/` and a `lossnet/` piece) and the values
  specific to that run (at least `wandb.name`).
- **Shared settings live in the pieces**, not in experiment files:
  `configs/data/` (data, eval, checkpointing, wandb), `configs/tasknet/` (a task-net and
  its own training recipe), `configs/lossnet/` (SEAL settings).
- **Loss-net settings are identical across task-nets.** A FlowMol and a Megalodon run of the
  same experiment must differ only in the `tasknet/` piece.
- **Each task-net keeps its own recipe** (epochs, batch size, optimizer, schedule) in its
  `tasknet/*.yaml`. Do not force one task-net's recipe on another.
- **One-off changes are overrides, not new files**: `--set key.path=value` or the env vars of
  `slurm/qm9/train.sh`. They are recorded in `outputs/<jobid>/config.yaml`. Do not write
  temporary config copies (the old `logs/derived_configs/` mechanism is gone).
- A change worth keeping becomes a new experiment file or a change to a piece.

## Outputs, logs, scripts

- Results of a job go only to `outputs/<jobid>/` (merged `config.yaml`, `configs/{experiment,data,tasknet,lossnet}.yaml`, `checkpoints/{last,best}.ckpt`,
  `val_metrics.csv`, `data/` (generated molecules), `test_metrics.csv`).
- `logs/` holds only Slurm `.log` files (`<jobid>_<jobname>_{out,error}.log`).
- Slurm scripts are `.sh` under `slurm/<area>/`, named by what they do. Partition `gpu`;
  `--time=48:00:00`, `--mem=80GB`, `--gres=gpu:1`; logs `./logs/%A_%x_{out,error}.log`;
  header `set -euo pipefail`, `cd "$SLURM_SUBMIT_DIR"`, `conda activate`.
- Run Python with `-u`. Training and evaluation run through Slurm, not on the login node.
- Names are lowercase `snake_case`; no `_final`, `_new`, `_v2` suffixes.
- Do not drop files in the repo root (scratch output belongs in `outputs/` or outside the repo).

## Task-net interface

Any task-net must provide, in the host's DGL node order and with the host's one-hot sizes
(atom types from `dataset.atom_map`, 6 charges, 4 kekulized bond types):

| Method | Returns |
|--------|---------|
| `forward_train(g, epoch)` | `({x, a, c, e} losses, {'x': x_hat}, node_batch_idx)`; `x_hat` keeps its gradient |
| `predict_x(g)` | `(x_hat, node_batch_idx)` in eval mode, no gradient (confidence probe) |
| `sample_graph(n_atoms, n_timesteps)` | batched DGL graph with `x_1`, `a_1`, `c_1`, `e_1` (turned into `SampledMolecule` by the host) |
| `make_optimizer()`, `lr_scheduler_params`, `gradient_clip_value` | the task-net's own optimizer, schedule and clip |

The x̂ given to the loss-net is the task-net's final prediction (after self-conditioning,
`x_t → x̂'_1 → x̂_1`). Reference implementation: `tasknet/flowmol/models/megalodon_tasknet.py`.

To add a task-net:
1. Source in `tasknet/<name>/`; an adapter implementing the table above.
2. A branch for `mol_fm.tasknet: <name>` in the host (`FlowMol.__init__`, `_forward_pass`,
   `_vf_predict_x`, `sample`, `configure_optimizers`). Import its dependencies lazily.
3. `configs/tasknet/<name>.yaml` with its own recipe, and the experiment files.
4. Check: `python evaluation/check_tasknet_interface.py configs/experiments/qm9/<name>/mh_const.yaml`.
5. FlowMol-only features (fake atoms, geometry distortion) must have no effect on it.

## Loss-net

- Architecture keys: `linear`, `graphormer`, `gvpgnn`, `megalodon` (reserved, not built yet).
  New architectures go in `lossnet/<name>.py` plus a branch in `lossnet/lossnet.py:build_loss_net`.
- Inputs are fixed: coordinates + gold atom types, charges and bonds (`input_mode=coords_plus_gt_ace`).
- Old keys `graph` / `denoiser` are still accepted so earlier checkpoints load.

## Behaviour

Structure or config changes must not change what an existing experiment computes or logs.
Compare the merged `config.yaml` of a run before and after a change.

## Environments

`flowmol_bw` (FlowMol only) and `seal3ds_mol` (FlowMol + Megalodon). Both must keep working;
Megalodon's dependencies are imported only when `tasknet: megalodon`.
