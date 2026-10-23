# Scalar log-sum-exp geometry margin

This ports Jeny's log-sum-exp experiment to the refactored `lossnet` package.
It preserves existing aggregation modes and adds `delta_combine: logsumexp`.

For each molecule, compute coordinate RMSE `r`, bond-length RMS error `b`, and
direct bond-angle RMS error `a` against gold. Bond topology comes from gold;
fake atoms are excluded by the existing geometry pipeline. The scalar target is:

```text
delta = T * logsumexp([w_r*r, w_b*b, w_a*a] / T)
loss_net = mean(relu(delta - E(prediction) + E(gold)))
```

The implementation follows the pose repo's raw weighted aggregator: no EMA
normalization, averaging, RMSE rescaling, or `T*log(K)` subtraction. For three
zero components the target is `T*log(3)`, not zero. Float32 reductions improve
stability with half-precision inputs; temperature must be finite and positive.

The supplied experiment uses weights `[1,1,1]`, `T=0.01`, one scalar energy head,
and a hinge objective. Temperature is an initial setting, not an established
optimum for QM9. Raw coordinate/bond terms use Angstrom and angles use radians,
so equal coefficients do not ensure equal influence. This experiment changes
both aggregation and scale treatment relative to normalized-target experiments.

## Configuration and launch

The new loss-net piece inherits `lossnet/seal_base` and overrides its regression
objective with hinge margin. The experiment inherits the current shared QM9 and
FlowMol settings, including the current shared loss-net backbone; it does not
claim to recreate every legacy denoiser setting from before the refactor.

```bash
sbatch slurm/qm9/train.sh flowmol/seal_single_logsumexp
```

Use the existing environment/path overrides in the Slurm workflow for your
machine. The default dataset paths and conda initialization are cluster-specific.
Do not point a config at processed tensors with a different atom-channel order.
Temperature can be overridden without copying configs:

```bash
sbatch slurm/qm9/train.sh flowmol/seal_single_logsumexp \
  --set mol_fm.seal_config.delta_temperature=0.1
```

The merged config records temperature, terms, and coefficients. The composer
logs `delta_temperature` along with the existing component diagnostics. Its
unused EMA buffers remain at their defaults for this mode.

## Validation

From the repository root in the FlowMol environment:

```bash
PYTHONPATH="$PWD/tasknet:$PWD" python -m unittest discover \
  -s tests -p test_logsumexp_margin.py -v
```

The dedicated tests cover weighted outputs and gradients, zero-input offset,
temperatures, half-precision extremes, and unchanged linear/normalized modes.
Legacy local `test_combined_margin.py` targets the previous package layout and
is not part of this change. No datasets, checkpoints, logs, or local experiment
outputs are required in the commit.
