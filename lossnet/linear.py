"""MLP loss-net backbone: per-atom MLP on the shared node features, mean over real atoms.

No pair features and no message passing; the baseline that the graph backbones
are compared against.
"""

from __future__ import annotations

import torch
from torch import nn

from lossnet.features import FeatureBatch, masked_mean_pool


class LinearBackbone(nn.Module):
    def __init__(
        self,
        node_dim: int,
        edge_dim: int,
        width: int = 256,
        layers: int = 3,
        dropout: float = 0.0,
        **_,
    ):
        super().__init__()
        self.out_dim = width
        mlp = []
        dim = node_dim
        for _ in range(layers):
            mlp.extend([nn.Linear(dim, width), nn.SiLU(), nn.Dropout(dropout)])
            dim = width
        self.node_mlp = nn.Sequential(*mlp)

    def forward(self, f: FeatureBatch) -> torch.Tensor:
        return masked_mean_pool(self.node_mlp(f.node), f.real, f.node_batch_idx, f.g.batch_size)
