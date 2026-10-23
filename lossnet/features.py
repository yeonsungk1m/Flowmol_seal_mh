"""Graph and node-feature helpers shared by the loss-net backbones."""

from __future__ import annotations

from typing import Optional, Tuple

import dgl
import torch
import torch.nn.functional as F


def bonds_only_edge_mask(g: dgl.DGLGraph, edge_feat_key: str = "e_1_true") -> torch.Tensor:
    e = g.edata[edge_feat_key]
    bond_idx = e.argmax(dim=-1)
    return bond_idx != 0


def select_topology_graph(g: dgl.DGLGraph, topology: str) -> dgl.DGLGraph:
    if topology == "complete":
        return g
    if topology == "bonds_only":
        mask = bonds_only_edge_mask(g)
        if mask.sum() == 0:
            return g
        return dgl.edge_subgraph(g, mask, relabel_nodes=False, store_ids=True)
    raise ValueError(f"Unknown topology: {topology}")


def pack_node_features(
    positions: torch.Tensor,
    node_batch_idx: torch.Tensor,
    batch_num_nodes: torch.Tensor,
    atom_types: Optional[torch.Tensor] = None,
    charges: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
    batch_size = int(batch_num_nodes.shape[0])
    n_max = int(batch_num_nodes.max().item())
    device = positions.device
    dtype = positions.dtype

    x_pad = torch.zeros(batch_size, n_max, 3, device=device, dtype=dtype)
    mask = torch.zeros(batch_size, n_max, device=device, dtype=torch.bool)
    a_pad = None
    c_pad = None
    if atom_types is not None:
        a_pad = torch.zeros(
            batch_size, n_max, atom_types.shape[-1], device=device, dtype=atom_types.dtype
        )
    if charges is not None:
        c_pad = torch.zeros(
            batch_size, n_max, charges.shape[-1], device=device, dtype=charges.dtype
        )

    node_offset = 0
    for i in range(batch_size):
        n_i = int(batch_num_nodes[i].item())
        x_pad[i, :n_i] = positions[node_offset:node_offset + n_i]
        mask[i, :n_i] = True
        if a_pad is not None:
            a_pad[i, :n_i] = atom_types[node_offset:node_offset + n_i]
        if c_pad is not None:
            c_pad[i, :n_i] = charges[node_offset:node_offset + n_i]
        node_offset += n_i

    return x_pad, mask, a_pad, c_pad


def build_padded_adjacency(
    g: dgl.DGLGraph,
    batch_num_nodes: torch.Tensor,
    topology: str,
) -> torch.Tensor:
    batch_size = int(batch_num_nodes.shape[0])
    n_max = int(batch_num_nodes.max().item())
    device = g.device
    adj = torch.zeros(batch_size, n_max, n_max, device=device, dtype=torch.float32)

    if topology == "complete":
        for i in range(batch_size):
            n_i = int(batch_num_nodes[i].item())
            adj[i, :n_i, :n_i] = 1.0
        return adj

    src, dst = g.edges()
    node_batch_idx = torch.arange(batch_size, device=device).repeat_interleave(g.batch_num_nodes())
    offsets = torch.cumsum(F.pad(batch_num_nodes, (1, 0))[:-1], dim=0)
    local_idx = torch.arange(g.num_nodes(), device=device) - offsets.repeat_interleave(batch_num_nodes)

    edge_keep = bonds_only_edge_mask(g)
    src_k = src[edge_keep]
    dst_k = dst[edge_keep]
    b_e = node_batch_idx[src_k]
    adj[b_e, local_idx[src_k], local_idx[dst_k]] = 1.0

    for i in range(batch_size):
        n_i = int(batch_num_nodes[i].item())
        if n_i > 0:
            adj[i, :n_i, :n_i].fill_diagonal_(0.0)
            adj[i, :n_i, :n_i].diagonal().fill_(1.0)
        if n_i > 1 and adj[i, :n_i, :n_i].sum() <= n_i:
            adj[i, :n_i, :n_i] = 1.0

    return adj


def _finalize_energy(raw: torch.Tensor, n_energy_heads: int) -> torch.Tensor:
    """(B, H) head output -> (B,) when H==1, else (B, H)."""
    if n_energy_heads == 1:
        return raw.squeeze(-1)
    return raw


def fake_atom_mask(atom_types: Optional[torch.Tensor], fake_atoms: bool) -> Optional[torch.Tensor]:
    """True on padding atoms. ``atom_types`` is one-hot (N, A)."""
    if not fake_atoms or atom_types is None:
        return None
    return atom_types.argmax(dim=-1) == (atom_types.shape[-1] - 1)
