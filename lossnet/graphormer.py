"""Graphormer-style loss-net backbone (seal-mol EarlyFusionLossNet without its heads).

Node features become tokens, edge features become a per-attention-head pair
bias, and a CLS token summarizes the molecule. Fake atoms are masked as keys.
"""

from __future__ import annotations

import math

import torch
from torch import nn

from lossnet.features import FeatureBatch, dense_edges, dense_nodes


class Block(nn.Module):
    def __init__(self, width: int, heads: int, dropout: float):
        super().__init__()
        self.heads = heads
        self.q = nn.Linear(width, width)
        self.k = nn.Linear(width, width)
        self.v = nn.Linear(width, width)
        self.o = nn.Linear(width, width)
        self.ln1 = nn.LayerNorm(width)
        self.ln2 = nn.LayerNorm(width)
        self.mlp = nn.Sequential(nn.Linear(width, width), nn.GELU(), nn.Linear(width, width))
        self.drop = nn.Dropout(dropout)

    def forward(self, x, bias, valid):
        b, n, d = x.shape
        z = self.ln1(x)
        q, k, v = [layer(z).reshape(b, n, self.heads, d // self.heads).transpose(1, 2)
                   for layer in (self.q, self.k, self.v)]
        score = (q @ k.transpose(-1, -2)) / math.sqrt(d // self.heads) + bias
        score = score.masked_fill(~valid[:, None, None, :], float("-inf"))
        out = (self.drop(score.softmax(-1)) @ v).transpose(1, 2).reshape(b, n, d)
        x = x + self.drop(self.o(out))
        return x + self.drop(self.mlp(self.ln2(x)))


class GraphormerBackbone(nn.Module):
    def __init__(
        self,
        node_dim: int,
        edge_dim: int,
        width: int = 256,
        layers: int = 2,
        heads: int = 4,
        dropout: float = 0.5,
        **_,
    ):
        super().__init__()
        if width % heads:
            raise ValueError("graphormer width must be divisible by attention heads")
        self.heads = heads
        self.out_dim = width
        self.encoder = nn.Sequential(nn.Linear(node_dim, width), nn.SiLU(),
                                     nn.Linear(width, width), nn.SiLU(), nn.LayerNorm(width))
        self.edge_encoder = nn.Sequential(nn.Linear(edge_dim, width),
                                          nn.GELU(), nn.Linear(width, heads))
        self.cls = nn.Parameter(torch.randn(1, 1, width) * .02)
        self.cls_to_atom = nn.Parameter(torch.zeros(heads))
        self.atom_to_cls = nn.Parameter(torch.zeros(heads))
        self.cls_self = nn.Parameter(torch.zeros(heads))
        self.blocks = nn.ModuleList([Block(width, heads, dropout) for _ in range(layers)])
        self.norm = nn.LayerNorm(width)

    def forward(self, f: FeatureBatch) -> torch.Tensor:
        x = dense_nodes(f.g, self.encoder(f.node))
        real = dense_nodes(f.g, f.real.unsqueeze(-1)).squeeze(-1)
        b, n, _ = x.shape
        # Diagonal and padding pairs are not edges, so their bias stays zero.
        pair_bias = dense_edges(f.g, self.edge_encoder(f.edge)).permute(0, 3, 1, 2)
        bias = x.new_zeros(b, self.heads, n + 1, n + 1)
        bias[:, :, 1:, 1:] = pair_bias
        bias[:, :, 0, 1:] = self.cls_to_atom[None, :, None]
        bias[:, :, 1:, 0] = self.atom_to_cls[None, :, None]
        bias[:, :, 0, 0] = self.cls_self
        x = torch.cat((self.cls.expand(b, -1, -1), x), 1)
        valid = torch.cat((torch.ones(b, 1, dtype=torch.bool, device=x.device), real), 1)
        for block in self.blocks:
            x = block(x, bias, valid)
        return self.norm(x)[:, 0]
