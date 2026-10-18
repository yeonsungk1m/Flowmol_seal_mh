# QM9 experiments

## 1. Prepare data (once)

```bash
sbatch slurm/data/download.sh      # raw files: /data/bioai/data_kdh/molecule/{qm9_raw,geom_raw}/
sbatch slurm/data/prepare_qm9.sh   # after the download finishes
```

- `download.sh`: QM9 (gdb9) and GEOM-Drugs (MiDi pickles) from the sources the official FlowMol repo uses.
- `prepare_qm9.sh`: builds `/data/bioai/data_kdh/molecule/qm9_flowmol/` with `utils/process_qm9.py`
  (the official FlowMol recipe: shuffle with `random_state=42`, 100k / rest / 10% split, drop
  uncharacterized and unsanitizable molecules). Paths live in `dataset` of `configs/data/qm9.yaml`.
- Then builds `energy_dist.npz`, the MMFF energy histogram of all training molecules, with
  `evaluation/build_energy_dist.py`. The final eval's `energy_js_div` needs it. Existing outputs are skipped.
- GEOM: `sbatch slurm/data/prepare_geom.sh` builds `geom_flowmol/` and `energy_dist.npz`; train with
  `sbatch slurm/geom/train.sh flowmol/<experiment>` (4 GPUs DDP, official FlowMol3 settings; past 48 h,
  continue with `RESUME=<jobid>`).

## 2. Train

```bash
bash slurm/qm9/submit_all.sh flowmol                          # all six, FlowMol
bash slurm/qm9/submit_all.sh mega_large mh_const mh_conf      # a subset, Megalodon
DRY_RUN=1 bash slurm/qm9/submit_all.sh mega_quick             # print the sbatch lines only
HEDGE_ETA=30 bash slurm/qm9/submit_all.sh flowmol mh_conf     # override a setting
sbatch slurm/qm9/train.sh flowmol/mh_conf --set training.trainer_args.max_epochs=50   # one run
bash slurm/qm9/submit_flowmol_grid.sh                        # every FlowMol + gvpgnn combination (17 jobs, top-3 checkpoints each)
TOPK=3 bash slurm/qm9/submit_all.sh flowmol mh_const         # keep and evaluate the best 3 checkpoints
```

One Slurm job per experiment file `configs/experiments/qm9/<tasknet>/<experiment>.yaml`.
Task-nets: `flowmol` (FlowMol3, its own recipe: 20 epochs, batch 128), `mega_large` and
`mega_quick` (Megalodon, its own recipe: 300 epochs, batch 100; `seal3ds_mol` env). Every
SEAL experiment uses the same loss-net settings (`configs/lossnet/seal_base.yaml`):
`type=dynamic`, `architecture=gvpgnn`, `input_mode=coords_plus_gt_ace`, `topology=complete`,
`train_mode=regression`, `energy_weight=1e-3`, `lr_loss=1e-4`.

| Experiment | Loss-net | Training target |
|------------|----------|-----------------|
| `baseline` | none | Flow matching only |
| `seal_single` | one energy | Δ = RMSD |
| `seal_multi` | one energy | Δ = rmse, bond, dihedral, each divided by its running mean, summed (`delta_combine=norm`) |
| `mh_const` | 3 heads, shared encoder | One target per head, head weights fixed at 1 |
| `mh_conf` | 3 heads, shared encoder | As `mh_const`, head weights from Hedge confidence (`conf_mode=both`) |
| `multi_lossnet` | 3 heads, one encoder per head (`trunk_mode=independent`) | As `mh_const` |

Overrides read by `train.sh` (unset = keep the config value): `SEED`, `EPOCHS`,
`BATCH_SIZE`, `EW`, `LL`, `TRAIN_MODE`, `DELTA_COMBINE`, `DELTA_TERMS`, `MH_TRUNK`,
`CONF_MODE`, `CONF_WEIGHTING`, `HEDGE_ETA`, `OBJECTIVE`, `SET="key=value ..."`, and any
`train.py` arguments after the config. See [config.md](config.md#how-a-run-is-configured).
At 300 epochs a Megalodon run may exceed the 48 h job limit; resume with
`python train.py --resume outputs/<jobid>`.

### One training step (SEAL `dynamic`)

1. Task-net forward once: its own loss (`{x, a, c, e}`) and the predicted pose `x̂`.
2. Loss-net update on `x̂` (gradient stopped) and the gold pose `x_gt`.
3. Task-net update: its own loss + `energy_weight × E(x̂)`, loss-net frozen.

### One epoch

Train → sample 100 molecules and score them → validation loss on 25% of the val split.
The checkpoint with the lowest `val_total_loss` is kept as "best".

## 3. Evaluate

Runs automatically at the end of `train.sh`. To rerun for a finished job:

```bash
sbatch slurm/qm9/evaluate.sh <train jobid>
```

Val-best checkpoint → 5000 molecules with the task-net's own sampling steps (FlowMol 250,
Megalodon `interpolant.timesteps`; `N_TIMESTEPS=` overrides) → split into 5 subsets of 1000.
Each metric is reported as the mean over subsets and a 95% interval
(`1.96 × std / √5`), as in the FlowMol3 paper. The interval does not include
seed-to-seed variation.

## 4. Output files

See [structure.md](structure.md#outputs-and-logs) for the folder layout.

### `val_metrics.csv` (one row per validation: once per epoch for QM9, every 0.05 epoch for GEOM)

| Columns | Meaning |
|---------|---------|
| `epoch`, `step` | Epoch index and global step of the validation |
| `is_best` | True when that validation set a new best (`best.ckpt` written then; `checkpointing.monitor` / `mode`). The last True is the final `best.ckpt`. After `--resume` new rows are appended to the same file |
| `val_total_loss` | Validation flow matching loss (weighted sum of the four below) |
| `x_val_loss`, `a_val_loss`, `c_val_loss`, `e_val_loss` | Coordinates / atom types / charges / bonds |
| `val_loss_net`, `val_energy`, `val_e_diff`, `val_mh_*`, ... | Loss-net statistics (SEAL runs only) |
| sampling columns | Same names as in `test_metrics.csv`, computed on 100 molecules |

### `test_metrics.csv` (one row; every metric also has `<name>_ci95`)

FlowMol3 paper metrics:

| Column | Better | Meaning |
|--------|--------|---------|
| `frac_valid_mols` | higher | Fraction that RDKit sanitizes as one fragment (% Valid) |
| `pb_valid` | higher | Fraction passing every PoseBusters check (% PB-Valid) |
| `reos_cum_dev` | lower | Functional-group deviation from the training set (FG Dev.). Reference is GEOM, so not meaningful for QM9 yet |
| `ood_rate` | lower | Fraction of ring systems not found in ChEMBL (OOD Rings) |
| `med_mmff_dE_relax` | lower | Median energy drop after MMFF94 minimization, kcal/mol. Stand-in for the paper's GFN2-xTB ΔE_relax |
| `med_mmff_relax_rmsd` | lower | Median RMSD between generated and MMFF-minimized geometry, Å |

Geometry checks (PoseBusters pass rates, all higher is better):

| Column | Check |
|--------|-------|
| `pb_bond_lengths` | Bond lengths within RDKit distance-geometry bounds (widened 25%) |
| `pb_bond_angles` | 1-3 distances within bounds (widened 25%) |
| `pb_internal_steric_clash` | No non-bonded pair closer than the lower bound (shrunk 30%) |
| `pb_double_bond_flatness` | C=C and its four substituents within 0.25 Å of a plane |
| `pb_aromatic_ring_flatness`, `pb_non-aromatic_ring_non-flatness` | Ring planarity checks |
| `pb_internal_energy` | UFF energy within 100× the mean of 50 RDKit conformers |
| `frac_mols_stable_valence` | Every atom has a valid valence |

Megalodon QM9 benchmark (Megalodon paper, Table 7), computed with Megalodon's own code
(`tasknet/flowmol/analysis/megalodon_metrics.py`):

| Column | Better | Meaning |
|--------|--------|---------|
| `atom_stable_std` | higher | Fraction of atoms with an allowed valence, standard EDM / MiDi table (`frac_atoms_stable` uses the training-data table, which is looser) |
| `mol_stable_std` | higher | Fraction of molecules whose atoms are all stable, same table |
| `valid_connected` | higher | One fragment and sanitizes with RDKit (`frac_valid_mols` only needs the largest fragment to sanitize) |
| `bond_length_w1` | lower | Wasserstein distance of bond lengths to the training set, weighted by bond type |
| `bond_angle_w1` | lower | Same for bond angles, weighted by central atom type |
| `dihedral_w1` | lower | Same for torsions, weighted by central bond type (valid molecules only) |

The `*_w1` columns need `train_geometry_stats.pkl` in `dataset.processed_data_dir`
(built by `slurm/data/prepare_qm9.sh` via `evaluation/build_geometry_stats.py`); without it only
the three 2D columns are written. All six are also logged per epoch (100 molecules) to wandb and `val_metrics.csv`.

Other columns: `energy_js_div` (JS divergence of the MMFF energy distribution against the
training set), `frac_connected`, `frac_atoms_stable`, `avg_frag_frac`,
`avg_num_components`, `flag_rate`, `n_relaxed`, `n_skipped_*`.

Known issue: when a PoseBusters check cannot be computed (often `pb_internal_energy`, when
RDKit cannot embed a strained QM9 ring system), it is NaN and counts as a pass in
`pb_valid`.

## 5. wandb

Runs log to project `flowmol`, entity `SEAL-multi_head` (set in `configs/data/qm9.yaml`).
Training and validation losses and the per-epoch sampling metrics are logged;
`test_metrics.csv` is not. The account needs `wandb login` on the master node; compute
nodes read the same `~/.netrc`.
