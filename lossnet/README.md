# lossnet

SEAL loss-net and everything used to train it. Imported as `lossnet.<module>`.

The loss-net scores one pose: coordinates (the task-net prediction `x̂` or gold `x_gt`)
plus the gold atom types, charges and bonds (`input_mode=coords_plus_gt_ace`).
It returns an energy per molecule, `(B,)` for one head or `(B, H)` for multihead.

```
FlowMol._seal_dynamic_training_step (tasknet/flowmol/models/flowmol.py)
  loss-net update:  E(x̂.detach()), E(x_gt) -> MarginRMSELoss | MultiheadMarginLoss  (+ negatives)
  task-net update:  l_sup + energy_weight * E(x̂)
```

| Module | Role |
|--------|------|
| `lossnet.py` | `build_loss_net` (architecture / trunk_mode), `evaluate_pose_batch` |
| `linear.py` | `LinearMolLossNet` (architecture=linear) |
| `graphormer.py` | `GraphMolLossNet` (architecture=graphormer) |
| `gvpgnn.py` | `DenoiserMolLossNet` (architecture=gvpgnn) and the multihead trunks: `IndependentDenoiserLossNet`, `BranchedDenoiserLossNet` |
| `features.py` | Topology selection, padding, fake-atom mask |
| `loss.py` | `MarginRMSELoss` (single head), `MultiheadMarginLoss`, gold-anchor negative losses, `multihead_pose_energy` |
| `head_confidence.py` | Per-head ranking confidence and the weights derived from it (EMA / Hedge) |
| `margin/` | Margin Δ: RMSE, MMFF excess, geometry terms, delta mixing (`DeltaComposer`), multihead violations |
| `negative/` | Negative samplers: interpolation, noise, top-k, Langevin |

Experiment -> code path (`slurm/qm9/train.sh`):

| Experiment | Loss-net | Loss |
|------------|----------|------|
| `baseline` | none | flow matching only |
| `seal_single` | `DenoiserMolLossNet` | `MarginRMSELoss`, Δ = RMSE |
| `seal_multi` | `DenoiserMolLossNet` | `MarginRMSELoss`, Δ = `DeltaComposer`(rmse, bond, dihedral) |
| `mh_const` | `DenoiserMolLossNet` (H heads) | `MultiheadMarginLoss`, fixed head weights |
| `mh_conf` | `DenoiserMolLossNet` (H heads) | `MultiheadMarginLoss`, weights from `HeadConfidence` |
| `multi_lossnet` | `IndependentDenoiserLossNet` | `MultiheadMarginLoss`, fixed head weights |
