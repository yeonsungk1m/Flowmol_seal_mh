"""Graph-biased Transformer loss-net (architecture=graphormer)."""

from __future__ import annotations

import math
from typing import Optional

import dgl
import torch
import torch.nn as nn

from lossnet.features import _finalize_energy, build_padded_adjacency, pack_node_features


class _BiasedMHSA(nn.Module):
    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.0):
        super().__init__()
        assert d_model % n_heads == 0
        self.h = n_heads
        self.d = d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        attn_bias: Optional[torch.Tensor] = None,
        key_padding_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        B, L, _ = x.shape
        qkv = self.qkv(x).reshape(B, L, 3, self.h, self.d).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn = (q @ k.transpose(-2, -1)) / math.sqrt(self.d)
        if attn_bias is not None:
            attn = attn + attn_bias
        if key_padding_mask is not None:
            invalid = ~key_padding_mask
            attn = attn.masked_fill(invalid[:, None, None, :], float("-inf"))
        attn = torch.softmax(attn, dim=-1)
        attn = torch.nan_to_num(attn, nan=0.0)
        attn = self.dropout(attn)
        out = (attn @ v).transpose(1, 2).reshape(B, L, -1)
        return self.proj(out)


class _TransformerBlock(nn.Module):
    def __init__(
        self,
        d_model: int,
        n_heads: int,
        mlp_ratio: float = 2.0,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = _BiasedMHSA(d_model, n_heads, dropout)
        self.norm2 = nn.LayerNorm(d_model)
        hidden = int(d_model * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x, attn_bias=None, key_padding_mask=None):
        x = x + self.attn(self.norm1(x), attn_bias=attn_bias, key_padding_mask=key_padding_mask)
        x = x + self.mlp(self.norm2(x))
        return x


class GraphMolLossNet(nn.Module):
    """Pose-style graph-biased Transformer energy net, adapted to variable-size molecules."""

    def __init__(
        self,
        input_mode: str = "coords_plus_gt_ace",
        n_atom_types: int = 10,
        n_charges: int = 6,
        d_model: int = 128,
        n_layers: int = 4,
        n_heads: int = 4,
        mlp_ratio: float = 2.0,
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

        self.in_proj = nn.Linear(in_dim, d_model)
        self.cls = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.blocks = nn.ModuleList([
            _TransformerBlock(d_model, n_heads, mlp_ratio, dropout)
            for _ in range(n_layers)
        ])
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, self.n_energy_heads),
        )
        self.noedge_bias = nn.Parameter(torch.tensor(-2.0))

    def _attn_bias(self, adj: torch.Tensor, n_heads: int) -> torch.Tensor:
        B, N, _ = adj.shape
        bias = torch.zeros(B, n_heads, N + 1, N + 1, device=adj.device, dtype=adj.dtype)
        node_bias = torch.where(
            adj > 0,
            torch.zeros_like(adj),
            self.noedge_bias.expand_as(adj),
        )
        bias[:, :, 1:, 1:] = node_bias.unsqueeze(1)
        return bias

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
        if g is None:
            raise ValueError("GraphMolLossNet requires the DGL graph g for topology/adjacency")

        x_pad, mask, a_pad, c_pad = pack_node_features(
            positions, node_batch_idx, batch_num_nodes, atom_types, charges
        )
        feats = [x_pad]
        if self.input_mode == "coords_plus_gt_ace":
            feats.extend([a_pad, c_pad])
        h = self.in_proj(torch.cat(feats, dim=-1))

        B, N, _ = h.shape
        cls = self.cls.expand(B, -1, -1)
        z = torch.cat([cls, h], dim=1)

        key_padding = torch.cat([
            torch.ones(B, 1, device=mask.device, dtype=torch.bool),
            mask,
        ], dim=1)

        adj = build_padded_adjacency(g, batch_num_nodes, topology)
        attn_bias = self._attn_bias(adj, self.blocks[0].attn.h)

        for blk in self.blocks:
            z = blk(z, attn_bias=attn_bias, key_padding_mask=key_padding)

        z = self.ln_f(z)
        return _finalize_energy(self.head(z[:, 0]), self.n_energy_heads)
