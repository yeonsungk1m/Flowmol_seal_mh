# lossnet

SEAL loss-net and everything used to train it. Imported as `lossnet.<module>`.

```
LossNetInput (noisy state x_t a_t c_t e_t, t; candidate x a c e)
  -> EarlyFusionFeatures   shared node / edge features         features.py
  -> backbone              (B, D) pooled feature                linear.py | gvpgnn.py | graphormer.py
  -> EnergyHeads           one MLP per head: (B,) or (B, H)     lossnet.py
```

| Module | Role |
|--------|------|
| `lossnet.py` | `LossNet`, `EnergyHeads`, backbone registry, `build_lossnet` |
| `features.py` | `LossNetInput`, early-fusion features, packing helpers |
| `linear.py` | Per-atom MLP, mean over real atoms; no pair features |
| `gvpgnn.py` | GVP message passing on the complete graph; geometry from candidate coordinates |
| `graphormer.py` | seal-mol Graphormer: tokens + per-head pair bias + CLS |
| `loss.py` | Loss-net objectives (single / multi head, gold-anchor negatives), task reward |
| `head_confidence.py` | Per-head ranking confidence and the weights derived from it |
| `margin/` | Margin Δ: RMSE, MMFF excess, geometry terms, delta mixing, multi-head violations |
| `negative/` | Negative samplers: interpolation, noise, top-k, Langevin |

A new backbone takes `(node_dim, edge_dim, width, dropout, **kwargs)`, sets `out_dim`,
maps a `FeatureBatch` to `(B, out_dim)`, and is added to `BACKBONES` in `lossnet.py`.
