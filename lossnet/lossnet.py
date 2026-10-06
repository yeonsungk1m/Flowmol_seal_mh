"""SEAL loss-net: shared early-fusion features -> backbone -> one MLP per energy head.

  single (n_heads=1): energy (B,)
  multi  (n_heads=H): energy (B, H), columns in ``head_order``

Lower energy means a candidate more compatible with the noisy state.
Backbones take a ``FeatureBatch`` and return a pooled (B, out_dim) feature.
"""

from __future__ import annotations

from typing import Dict, Optional

import torch
from torch import nn

from lossnet.features import EarlyFusionFeatures, LossNetInput
from lossnet.graphormer import GraphormerBackbone
from lossnet.gvpgnn import GVPGNNBackbone
from lossnet.linear import LinearBackbone

BACKBONES = {
    "linear": LinearBackbone,
    "gvpgnn": GVPGNNBackbone,
    "graphormer": GraphormerBackbone,
}


class EnergyHeads(nn.Module):
    """One MLP per energy head on the shared pooled feature."""

    def __init__(self, in_dim: int, n_heads: int, hidden: Optional[int] = None):
        super().__init__()
        hidden = int(hidden or in_dim)
        self.n_heads = int(n_heads)
        self.heads = nn.ModuleList([
            nn.Sequential(nn.Linear(in_dim, hidden), nn.GELU(), nn.Linear(hidden, 1))
            for _ in range(self.n_heads)
        ])

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        energy = torch.cat([head(z) for head in self.heads], dim=-1)
        return energy.squeeze(-1) if self.n_heads == 1 else energy


class LossNet(nn.Module):
    def __init__(
        self,
        n_cat: Dict[str, int],
        n_heads: int = 1,
        backbone: str = "graphormer",
        condition_on_input: bool = True,
        width: int = 256,
        head_hidden: Optional[int] = None,
        dropout: float = 0.5,
        embed_dim: int = 64,
        time_dim: int = 64,
        rbf_centers: int = 32,
        rbf_cutoff: float = 6.0,
        backbone_kwargs: Optional[dict] = None,
    ):
        super().__init__()
        if backbone not in BACKBONES:
            raise ValueError(f"Unknown loss-net backbone {backbone!r}. Choose from {sorted(BACKBONES)}.")
        self.condition_on_input = bool(condition_on_input)
        self.features = EarlyFusionFeatures(
            n_cat, condition_on_input=condition_on_input, embed_dim=embed_dim,
            time_dim=time_dim, rbf_centers=rbf_centers, rbf_cutoff=rbf_cutoff,
        )
        self.backbone = BACKBONES[backbone](
            self.features.node_dim, self.features.edge_dim,
            width=width, dropout=dropout, **dict(backbone_kwargs or {}),
        )
        self.heads = EnergyHeads(self.backbone.out_dim, n_heads, head_hidden)

    def forward(self, inp: LossNetInput) -> torch.Tensor:
        return self.heads(self.backbone(self.features(inp)))


LOSSNET_KEYS = (
    "backbone", "condition_on_input", "width", "head_hidden", "dropout",
    "embed_dim", "time_dim", "rbf_centers", "rbf_cutoff", "backbone_kwargs",
)


def build_lossnet(cfg: Optional[dict], n_cat: Dict[str, int], n_heads: int) -> LossNet:
    """Build from the ``seal_config.lossnet`` group. ``candidate_categories`` is read by the caller."""
    cfg = dict(cfg or {})
    unknown = set(cfg) - set(LOSSNET_KEYS) - {"candidate_categories"}
    if unknown:
        raise ValueError(f"Unknown seal_config.lossnet keys: {sorted(unknown)}")
    return LossNet(n_cat, n_heads=n_heads, **{k: cfg[k] for k in LOSSNET_KEYS if k in cfg})
