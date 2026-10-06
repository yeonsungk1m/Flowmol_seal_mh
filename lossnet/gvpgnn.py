"""GVP-GNN loss-net backbone on the complete molecular graph.

The shared node / edge features are the GVP scalar and edge inputs. Message
geometry (unit edge vectors and distance RBF) comes from the candidate
coordinates. Vector channels start at zero; scalars are mean-pooled over real atoms.
"""

from __future__ import annotations

import dgl
import dgl.function as fn
import torch
from torch import nn

from flowmol.models.gvp import GVPConv, _norm_no_nan
from flowmol.utils.embedding import _rbf
from lossnet.features import FeatureBatch, masked_mean_pool


class GVPGNNBackbone(nn.Module):
    def __init__(
        self,
        node_dim: int,
        edge_dim: int,
        width: int = 128,
        layers: int = 4,
        edge_width: int = 64,
        vec_channels: int = 16,
        n_message_gvps: int = 3,
        n_update_gvps: int = 3,
        n_cp_feats: int = 0,
        rbf_dmax: float = 10.0,
        rbf_dim: int = 16,
        message_norm: str = "sum",
        dropout: float = 0.0,
        **_,
    ):
        super().__init__()
        self.out_dim = width
        self.vec_channels = vec_channels
        self.rbf_dmax = rbf_dmax
        self.rbf_dim = rbf_dim
        self.scalar_embedding = nn.Sequential(
            nn.Linear(node_dim, width), nn.SiLU(),
            nn.Linear(width, width), nn.SiLU(), nn.LayerNorm(width),
        )
        self.edge_embedding = nn.Sequential(
            nn.Linear(edge_dim, edge_width), nn.SiLU(),
            nn.Linear(edge_width, edge_width), nn.SiLU(), nn.LayerNorm(edge_width),
        )
        self.conv_layers = nn.ModuleList([
            GVPConv(
                scalar_size=width,
                vector_size=vec_channels,
                n_cp_feats=n_cp_feats,
                edge_feat_size=edge_width,
                n_message_gvps=n_message_gvps,
                n_update_gvps=n_update_gvps,
                message_norm=message_norm,
                rbf_dmax=rbf_dmax,
                rbf_dim=rbf_dim,
                dropout=dropout,
            )
            for _ in range(layers)
        ])

    def _precompute_distances(self, g: dgl.DGLGraph, positions: torch.Tensor):
        with g.local_scope():
            g.ndata["x_d"] = positions
            g.apply_edges(fn.u_sub_v("x_d", "x_d", "x_diff"))
            dij = _norm_no_nan(g.edata["x_diff"], keepdims=True) + 1e-8
            x_diff = g.edata["x_diff"] / dij
            d = _rbf(dij.squeeze(1), D_max=self.rbf_dmax, D_count=self.rbf_dim)
        return x_diff, d

    def forward(self, f: FeatureBatch) -> torch.Tensor:
        positions = f.positions
        scalars = self.scalar_embedding(f.node)
        vecs = positions.new_zeros(positions.shape[0], self.vec_channels, 3)
        x_diff, d = self._precompute_distances(f.g, positions)
        edge_feats = self.edge_embedding(f.edge)
        for conv in self.conv_layers:
            scalars, vecs = conv(
                f.g,
                scalar_feats=scalars,
                coord_feats=positions,
                vec_feats=vecs,
                edge_feats=edge_feats,
                x_diff=x_diff,
                d=d,
            )
        return masked_mean_pool(scalars, f.real, f.node_batch_idx, f.g.batch_size)
