"""Per-atom MLP loss-net (architecture=linear)."""

from __future__ import annotations

from typing import Optional

import dgl
import torch
import torch.nn as nn

from lossnet.features import _finalize_energy


class LinearMolLossNet(nn.Module):
    """Per-atom MLP → mean pool → energy. Topology is ignored."""

    def __init__(
        self,
        input_mode: str = "coords_plus_gt_ace",
        n_atom_types: int = 10,
        n_charges: int = 6,
        d_model: int = 128,
        n_layers: int = 3,
        dropout: float = 0.0,
        n_energy_heads: int = 1,
        **kwargs,
    ):
        super().__init__()
        self.input_mode = input_mode
        self.n_energy_heads = int(n_energy_heads)
        in_dim = 3
        if input_mode == "coords_plus_gt_ace":
            in_dim += n_atom_types + n_charges

        layers = []
        dim = in_dim
        for _ in range(n_layers):
            layers.extend([
                nn.Linear(dim, d_model),
                nn.SiLU(),
                nn.Dropout(dropout),
            ])
            dim = d_model
        self.node_mlp = nn.Sequential(*layers)
        self.energy_head = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.SiLU(),
            nn.Linear(d_model, self.n_energy_heads),
        )

    def forward(
        self,
        positions: torch.Tensor,
        node_batch_idx: torch.Tensor,
        batch_num_nodes: torch.Tensor,
        atom_types: Optional[torch.Tensor] = None,
        charges: Optional[torch.Tensor] = None,
        g: Optional[dgl.DGLGraph] = None,
        topology: str = "complete",
    ) -> torch.Tensor:
        feats = [positions]
        if self.input_mode == "coords_plus_gt_ace":
            if atom_types is None or charges is None:
                raise ValueError("coords_plus_gt_ace requires atom_types and charges")
            feats.extend([atom_types, charges])

        h = self.node_mlp(torch.cat(feats, dim=-1))
        batch_size = batch_num_nodes.shape[0]
        pooled = torch.zeros(
            batch_size, h.shape[-1], device=h.device, dtype=h.dtype
        )
        pooled = pooled.scatter_add(
            0, node_batch_idx.unsqueeze(-1).expand_as(h), h
        )
        pooled = pooled / batch_num_nodes.clamp(min=1).unsqueeze(-1).to(pooled.dtype)
        return _finalize_energy(self.energy_head(pooled), self.n_energy_heads)
