# legacy

Test-time GBI and loss-net/xTB ranking analysis from the original `Flowmol_seal_mh`.
They call the old position-only loss-net API (`loss_net(positions=..., g=...)`) and
do not run against the current `lossnet/` package. Kept for reference only.

| File | Was |
|------|-----|
| `gbi.py` | `flowmol/analysis/gbi.py` |
| `eval_gbi_metrics.py`, `eval_gbi_weight_opt.py` | repo root |
| `analyze_reward_rmsd_ordering.py` | `fm3_evals/` |
