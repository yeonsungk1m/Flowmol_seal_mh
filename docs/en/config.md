# Configuration

## How a run is configured

One run = one experiment file under `configs/experiments/<dataset>/<tasknet>/`. It pulls in
shared pieces with `includes:` and adds what is specific to it:

```yaml
# configs/experiments/qm9/mega_large/mh_const.yaml
includes: [data/qm9, tasknet/mega_large, lossnet/mh_const]
wandb:
  name: qm9_mega_large_mh_const
```

| Piece | Holds |
|-------|-------|
| `configs/data/qm9.yaml` | Data, per-epoch evaluation, checkpointing, wandb. Same for every task-net |
| `configs/tasknet/<name>.yaml` | The task-net and its **own** training recipe (epochs, batch size, optimizer) |
| `configs/lossnet/<name>.yaml` | The SEAL loss-net settings. Same for every task-net |

Includes are merged in order (dicts merge, lists are replaced); the including file wins.
An included file can include others (`mega_large.yaml` includes `megalodon_base.yaml`).

On top of the merged file, values can be overridden at launch. Later ones win:

1. **`--set key.path=value`** on `train.py` (any key, parsed as YAML):
   `--set mol_fm.seal_config.conf_hedge_eta=30 training.trainer_args.max_epochs=50`
2. **Environment variables** read by `slurm/qm9/train.sh` (`EPOCHS`, `HEDGE_ETA`, `EW`, ...,
   or `SET="key=value key=value"`), which become `--set` entries. Unset means keep the config value.
3. The older **CLI flags** (`--lr`, `--seal_energy_weight`, ...; `tasknet/flowmol/model_utils/sweep_config.py`)
   still work as extra `train.py` arguments.

```bash
sbatch slurm/qm9/train.sh flowmol/mh_conf --set mol_fm.seal_config.conf_hedge_eta=30
HEDGE_ETA=30 EPOCHS=50 bash slurm/qm9/submit_all.sh flowmol mh_conf
```

The merged result is saved as `outputs/<jobid>/config.yaml`; its first line records the
task-net, the experiment file and the overrides. `configs/qm9_ctmc.yaml` (single-file FlowMol
config from before) still works with `train.py --config`.

## Config sections

"YAML only" below means there is no dedicated flag; `--set key.path=value` works for every key.

| Section | What it controls |
|---------|------------------|
| `training` | Output folder, batch size, epochs, devices, validation and sampling intervals |
| `wandb` | Project, entity, run name, mode |
| `lr_scheduler` | Task-net optimizer schedule |
| `dataset` | Processed data folder, atom types, dataset name |
| `checkpointing` | Which checkpoints to keep; `monitor` + `mode` pick "best" for the final eval (`BEST_METRIC`, `BEST_MODE`), e.g. `val_total_loss`/min or `pb_valid`/max |
| `mol_fm` | Task-net training (flow matching losses, priors, augmentation) and `seal_config` (loss-net) |
| `vector_field` | Task-net network size and sampling options |
| `interpolant_scheduler` | Noise-to-data interpolation schedule per modality |

## Task-net

Two task-nets are connected: **FlowMol** (`configs/tasknet/flowmol.yaml`, below) and
**Megalodon** (`mega_large.yaml`, `mega_quick.yaml`, next section). Select with `mol_fm.tasknet`.

### FlowMol — `configs/tasknet/flowmol.yaml`

### Flow formulation — `mol_fm.parameterization`

| Value | Meaning |
|-------|---------|
| `ctmc` (current) | Continuous flow matching for coordinates, discrete (CTMC) flow matching for atom types, charges and bonds. FlowMol3 |
| `endpoint`, `vector-field`, `dirichlet` | Formulations from earlier FlowMol versions |

### Network — `vector_field`

| Key | Current | Role | CLI |
|-----|---------|------|-----|
| `n_molecule_updates` | 6 | Number of Molecule Update Blocks | `--n_molecule_updates` |
| `n_hidden_scalars` | 256 | Scalar features per atom | `--n_hidden_scalars` |
| `n_vec_channels` | 32 | Vector features per atom | `--n_vec_channels` |
| `n_hidden_edge_feats` | 128 | Features per edge | `--n_hidden_edge_feats` |
| `n_message_gvps`, `n_update_gvps` | 3, 3 | GVP layers per message / node update | yes |
| `n_cp_feats` | 4 | Cross-product features inside GVPs | `--n_cp_feats` |
| `convs_per_update`, `n_recycles` | 1, 1 | Convolutions per update, recycling passes | yes |
| `rbf_dim`, `rbf_dmax` | 32, 10 | Distance embedding size and range (Å) | yes |
| `message_norm` | sum | How messages are aggregated | `--message_norm` |
| `self_conditioning` | True | x_t → x'_1 → x_1, the loss-net scores x_1 (FlowMol3) | YAML only |
| `scprop` | 0.5 | Training: a step is self-conditioned with probability `1 − scprop` | `--scprop` |
| `stochasticity` | 30 | Sampling only: how often discrete tokens can be re-masked (η in the paper) | YAML only |
| `high_confidence_threshold` | 0.9 | Sampling only: purity sampling threshold | YAML only |

`stochasticity` and `high_confidence_threshold` affect sampling, not training.

### Training — `mol_fm`, `lr_scheduler`, `training`

| Key | Current | Role | CLI / env |
|-----|---------|------|-----------|
| `lr_scheduler.base_lr` | 1e-4 | Task-net learning rate (Adam) | `--lr` / `SET=lr_scheduler.base_lr=...` |
| `lr_scheduler.warmup_length` | 0 | Warmup length in epochs | `--warmup_length` |
| `lr_scheduler.restart_interval`, `restart_type` | 0, linear | LR restarts (0 = off) | YAML only |
| `lr_scheduler.weight_decay` | 1e-12 | Adam weight decay (also used by the loss-net) | YAML only |
| `training.batch_size` | 128 | Molecules per batch (used when `max_num_edges` is empty) | `--batch_size` |
| `training.max_num_edges` | empty | Edge budget per batch (adaptive batching). Empty = fixed batch size | `--max_edges` |
| `training.trainer_args.max_epochs` | 20 | Epochs (paper: 20) | YAML only |
| `training.trainer_args.limit_val_batches` | 0.25 | Fraction of the val split used per validation | YAML only |
| `mol_fm.total_loss_weights` | x 3, a 0.4, c 1, e 2 | Weights of the per-modality flow matching losses | `--x_loss_weight` etc. |
| `mol_fm.distort_p`, `distort_t` | 0.2, 0.5 | Late-stage geometry distortion: fraction of atoms, time threshold | yes |
| `mol_fm.fake_atom_p`, `fake_atom_std` | 0.3, 1.0 | Fake atoms: max fraction added, position noise | yes |
| `mol_fm.time_scaled_loss` | True | Time weighting of the coordinate loss | `--time_scaled_loss` |

### Megalodon — `configs/tasknet/{mega_large,mega_quick}.yaml` (`mol_fm.tasknet: megalodon`)

Plugged in by `tasknet/flowmol/models/megalodon_tasknet.py`. The data, loss-net inputs,
SEAL loop and evaluation are unchanged; only the generator differs. Needs the `seal3ds_mol` env.

| Key | Current | Role |
|-----|---------|------|
| `megalodon.objective` | `fm` | `fm` (flow matching) or `diffusion`; picks `megalodon.objectives.<objective>` (`OBJECTIVE` env) |
| `megalodon.objectives.<objective>.loss` | from Megalodon's QM9 configs | Per-variable loss scales and loss clamps (after `loss_clamp_epoch_threshold`) |
| `megalodon.objectives.<objective>.interpolant` | fm: 100 steps, beta time sampling; diffusion: 500 steps | Megalodon interpolants. `timesteps` is also the default number of sampling steps |
| `megalodon.dynamics.model_name` | `mega_large` / `megav3` | Megalodon / Megalodon-quick |
| `megalodon.dynamics.model_args` | 10 layers, 256-dim (quick: 64-dim edges) | Network size. `atom_classes`, `edge_classes` are set from the data |
| `megalodon.use_self_conditioning` | True | x_t → x'_1 → x_1; the loss-net scores x_1 |
| `megalodon.self_conditioning_prob` | 0.5 | Training: probability a step takes the self-conditioned path |
| `megalodon.self_conditioning` | | Self-conditioning module layout |
| `megalodon.optimizer` | AdamW 1e-4, amsgrad, wd 1e-12 | Task-net optimizer |
| `megalodon.lr_scheduler` | linear warmup 1e-5 → 1e-4 over 1000 steps | Per-step LR schedule |
| `megalodon.gradient_clip_value` | 1.0 | Grad-norm clip on the task-net optimizer |
| `megalodon.ema` | True | EMA weights (0.999) for sampling and eval-mode predictions |
| `training.batch_size`, `max_epochs` | 100, 300 | Megalodon's own recipe |

Class counts come from the data (5 atom types, 6 charges, 4 kekulized bonds), not from
Megalodon's 17-atom / aromatic vocabulary, so released Megalodon weights cannot be loaded.
Diffusion's custom priors are the training-set marginals in `<processed_data_dir>/train_data_marginal_dists.pt` (`configs/data/qm9.yaml`).
`fake_atom_p` and `distort_p` are FlowMol-only and are forced to 0 for Megalodon.

## Loss-net — `mol_fm.seal_config`

### Run mode

| Key | Values (current) | Role | CLI / env |
|-----|------------------|------|-----------|
| `type` | `baseline` / **`dynamic`** / `static` | Off / trained alongside the task-net / frozen | `--seal_type` |
| `energy_weight` | 1e-3 | Weight of the loss-net energy added to the task-net loss | `--seal_energy_weight` / `EW` |
| `anneal` | false | Ramp `energy_weight` linearly over epochs | `--seal_anneal` |
| `lr_loss` | 1e-4 | Loss-net learning rate (Adam, constant, no schedule) | `--seal_lr_loss` / `LL` |

### Architecture

| Key | Values (current) | Role | CLI / env |
|-----|------------------|------|-----------|
| `architecture` | `linear` / `graphormer` / **`gvpgnn`** / `megalodon` | Loss-net encoder. `megalodon` is reserved and raises an error until it is connected | `--seal_architecture` |
| `loss_head_mode` | **`scalar`** / `multihead` | One energy, or one energy per geometry term | `--seal_loss_head_mode` |
| `trunk_mode` | **`shared`** / `independent` / `branched` | Multihead + `gvpgnn` only. Shared encoder / one full encoder per head / shared early layers then per-head layers | `--seal_trunk_mode` / `MH_TRUNK` |
| `multihead_head_order` | `[rmse, bond, dihedral]` | Heads to build (also `angle`, `clash`) | YAML only |
| `input_mode` | **`coords_plus_gt_ace`** / `coords_only` | Node/edge inputs: coordinates + gold atom types, charges, bonds; or coordinates only | `--seal_input_mode` |
| `topology` | **`complete`** / `bonds_only` | Message passing over all atom pairs or bonded pairs only | `--seal_topology` |

Old keys `graph` and `denoiser` are still accepted (read as `graphormer` and `gvpgnn`) so
earlier checkpoints load.

Size keys (YAML only):

| Architecture | Keys (default) |
|--------------|----------------|
| `gvpgnn` | `n_layers` 4, `n_hidden_scalars` 128, `n_hidden_edge_feats` 64, `n_vec_channels` 16, `n_message_gvps` 3, `n_update_gvps` 3, `n_cp_feats` 0, `rbf_dim` 16, `rbf_dmax` 10, `message_norm` sum, `dropout` 0 |
| `branched` trunk | `branch_depth` 2 (per-head GVP layers), `branch_scalar_size` 64 (`--seal_branch_depth`, `--seal_branch_scalar_size`) |
| `graphormer` | `d_model` 128, `n_layers` 4, `n_heads` 4, `mlp_ratio` 2.0, `dropout` 0 |
| `linear` | `d_model` 128, `n_layers` 3, `dropout` 0 |

### Training target and loss

The loss-net is trained on the task-net prediction `x̂` (gradient stopped) and the gold
pose `x_gt`.

| Key | Values (current) | Role | CLI / env |
|-----|------------------|------|-----------|
| `train_mode` | **`regression`** / `margin` | Regression: `E(x_gt)² + (E(x̂) − Δ)²`. Margin: hinge on `E(x̂) − E(x_gt)` against `margin_ratio·Δ` | `--seal_train_mode` / `TRAIN_MODE` |
| `margin_delta_mode` | **`rmse`** / `ff` / `rmse_ff` | Scalar Δ: coordinate RMSD, MMFF energy excess, or both | `--seal_margin_delta_mode` |
| `margin_alpha` | 1.0 | Scale on the RMSD part of Δ | `--seal_margin_alpha` |
| `ff_beta`, `ff_warmup_epochs`, `ff_fail_rate_disable` | 0, 1, 0.5 | MMFF part of Δ: weight, warmup, auto-off if MMFF fails too often | yes |
| `margin_ratio`, `margin_base_mode`, `margin_cali_beta` | 1, hinge, 1 | Margin mode only: target scale, hinge or calibrated hinge | yes |
| `delta_combine` | **`off`** / `linear` / `norm` / `logsumexp` / `gate` / `attn` | Scalar only: mix several geometry terms into one Δ. `norm` divides each by its running mean; `logsumexp` = `τ·log(mean exp(t/τ))` of those (`delta_logsumexp_tau`, default 1; 0 at the gold pose) | `DELTA_COMBINE` |
| `delta_terms` | `[rmse, bond, dihedral]` | Terms to mix (also `angle`, `clash`) | `DELTA_TERMS` |
| `delta_weights` | all 1 | Per-term weights | YAML only |
| `multihead_scale_mode` | **`running_mean`** / `fixed` | Multihead: divisor for each head's target | `--seal_multihead_scale_mode` |
| `multihead_margin_scales` | all 1 | Divisors when `fixed` | YAML only |
| `multihead_head_loss_weights` | all 1 (1/3 in `mh_const`, `multi_lossnet`) | Prior weight per head in the loss-net loss | YAML only |
| `multihead_pose_head_weights` | all 1 (1/3 in `mh_const`, `multi_lossnet`) | Prior weight per head in the task-net energy term. Sum 1 matches one scalar energy and Hedge | YAML only |
| `multihead_gt_anchor_weight` | 0 | Extra term holding gold energies down | YAML only |
| `dihedral_sin_threshold` | 0.1 | Skip near-linear dihedrals | YAML only |

Geometry terms, all measured against the gold pose: `rmse` coordinate RMSD (Å),
`bond` bond-length RMS (Å), `angle` bond-angle RMS (rad), `dihedral` dihedral RMS (rad),
`clash` non-bonded overlap (Å).

### Head confidence (multihead only)

Re-weights heads by how well each ranks poses on held-out molecules.

| Key | Values (current) | Role | CLI / env |
|-----|------------------|------|-----------|
| `conf_mode` | **`off`** / `pose` / `loss` / `both` | Which weights confidence changes: task-net energy term, loss-net loss, or both | `CONF_MODE` |
| `conf_weighting` | `ema` / `hedge` | EMA of confidence, or Hedge (accumulates, weights = softmax) | `--seal_conf_weighting` / `CONF_WEIGHTING` |
| `conf_hedge_eta` | 0.1 (5 in `mh_conf`) | Hedge step size: `s_k ← γ·s_k − η·(1 − accuracy_k)` per probe | `--seal_conf_hedge_eta` / `HEDGE_ETA` |
| `conf_hedge_gamma` | 1 (0.5 in `mh_conf`) | Discount on past Hedge scores; 1 = original Hedge. Sensitivity is `η/(1−γ)` | `HEDGE_GAMMA` |
| `conf_probe_interval` | 0.5 | Epochs between probes | `--seal_conf_probe_interval` |
| `conf_warmup_epochs` | 0.5 | No probes before this point | `--seal_conf_warmup_epochs` |
| `conf_probe_max_batches` | 64 | Val batches per probe | `--seal_conf_probe_max_batches` |
| `conf_ema_momentum`, `conf_gamma`, `conf_eps`, `conf_clip_min`, `conf_clip_max` | 0.7, 1, 0.05, 0.2, 2 | EMA path only | YAML only |

### Negative poses

Code default is off (`margin_negative_modes: ""`); `lossnet/seal_base.yaml` sets
`interpolation:4,noise:4` for every SEAL run. Modes `interpolation`, `noise`, `topk`,
`langevin` add extra poses to the loss-net loss and to the Hedge probe's ranking candidates; see `lossnet/negative/sampling.py` for
`margin_negative_k`, `margin_noise_std`, `margin_topk_*`, `margin_langevin_*`.
