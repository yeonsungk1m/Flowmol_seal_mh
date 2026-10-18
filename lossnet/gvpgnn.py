"""FlowMol-style GVP loss-nets (architecture=gvpgnn).

trunk_mode (multihead only):
  - shared: DenoiserMolLossNet, last linear maps to H energies (default)
  - independent: H full encoders; pair geometry is computed once
  - branched: shared early GVP layers, then one narrower GVP tail per head
"""

from __future__ import annotations

from typing import Optional, Sequence, Tuple

import dgl
import dgl.function as fn
import torch
import torch.nn as nn

from flowmol.models.gvp import GVPConv, _norm_no_nan
from flowmol.utils.embedding import _rbf
from lossnet.features import _finalize_energy, select_topology_graph


class DenoiserMolLossNet(nn.Module):
    """FlowMol-style GVP encoder with a scalar energy readout."""

    def __init__(
        self,
        input_mode: str = "coords_plus_gt_ace",
        n_atom_types: int = 10,
        n_charges: int = 6,
        n_bond_types: int = 4,
        n_hidden_scalars: int = 128,
        n_hidden_edge_feats: int = 64,
        n_vec_channels: int = 16,
        n_layers: int = 4,
        n_message_gvps: int = 3,
        n_update_gvps: int = 3,
        n_cp_feats: int = 0,
        rbf_dmax: float = 10.0,
        rbf_dim: int = 16,
        dropout: float = 0.0,
        message_norm: str = "sum",
        n_energy_heads: int = 1,
        **kwargs,
    ):
        super().__init__()
        self.input_mode = input_mode
        self.n_vec_channels = n_vec_channels
        self.rbf_dmax = rbf_dmax
        self.rbf_dim = rbf_dim
        self.n_bond_types = n_bond_types
        self.n_energy_heads = int(n_energy_heads)

        if input_mode == "coords_only":
            node_in = 1
        else:
            node_in = n_atom_types + n_charges

        self.scalar_embedding = nn.Sequential(
            nn.Linear(node_in, n_hidden_scalars),
            nn.SiLU(),
            nn.Linear(n_hidden_scalars, n_hidden_scalars),
            nn.SiLU(),
            nn.LayerNorm(n_hidden_scalars),
        )

        edge_in = rbf_dim + (n_bond_types if input_mode == "coords_plus_gt_ace" else 0)
        self.edge_embedding = nn.Sequential(
            nn.Linear(edge_in, n_hidden_edge_feats),
            nn.SiLU(),
            nn.Linear(n_hidden_edge_feats, n_hidden_edge_feats),
            nn.SiLU(),
            nn.LayerNorm(n_hidden_edge_feats),
        )

        self.conv_layers = nn.ModuleList([
            GVPConv(
                scalar_size=n_hidden_scalars,
                vector_size=n_vec_channels,
                n_cp_feats=n_cp_feats,
                edge_feat_size=n_hidden_edge_feats,
                n_message_gvps=n_message_gvps,
                n_update_gvps=n_update_gvps,
                message_norm=message_norm,
                rbf_dmax=rbf_dmax,
                rbf_dim=rbf_dim,
                dropout=dropout,
            )
            for _ in range(n_layers)
        ])

        self.energy_head = nn.Sequential(
            nn.Linear(n_hidden_scalars, n_hidden_scalars),
            nn.SiLU(),
            nn.Linear(n_hidden_scalars, self.n_energy_heads),
        )

    def _precompute_distances(self, g: dgl.DGLGraph, positions: torch.Tensor):
        with g.local_scope():
            g.ndata["x_d"] = positions
            g.apply_edges(fn.u_sub_v("x_d", "x_d", "x_diff"))
            dij = _norm_no_nan(g.edata["x_diff"], keepdims=True) + 1e-8
            x_diff = g.edata["x_diff"] / dij
            d = _rbf(dij.squeeze(1), D_max=self.rbf_dmax, D_count=self.rbf_dim)
        return x_diff, d

    def forward(
        self,
        positions: torch.Tensor,
        node_batch_idx: torch.Tensor,
        batch_num_nodes: torch.Tensor,
        atom_types: Optional[torch.Tensor] = None,
        charges: Optional[torch.Tensor] = None,
        g: Optional[dgl.DGLGraph] = None,
        topology: str = "complete",
        geom: Optional[Tuple[dgl.DGLGraph, torch.Tensor, torch.Tensor]] = None,
    ) -> torch.Tensor:
        if g is None and geom is None:
            raise ValueError("DenoiserMolLossNet requires the DGL graph g")

        # ``geom`` is an optional (g_topo, x_diff, d) cache. Callers that omit it,
        # including every scalar run, execute the historical preprocessing path.
        if geom is None:
            g_topo = select_topology_graph(g, topology)
        else:
            g_topo = geom[0]

        if self.input_mode == "coords_only":
            node_in = torch.ones(positions.shape[0], 1, device=positions.device, dtype=positions.dtype)
        else:
            if atom_types is None or charges is None:
                raise ValueError("coords_plus_gt_ace requires atom_types and charges")
            node_in = torch.cat([atom_types, charges], dim=-1)

        scalars = self.scalar_embedding(node_in)
        vecs = torch.zeros(
            positions.shape[0], self.n_vec_channels, 3,
            device=positions.device, dtype=positions.dtype,
        )

        if geom is None:
            x_diff, d = self._precompute_distances(g_topo, positions)
        else:
            x_diff, d = geom[1], geom[2]
        if self.input_mode == "coords_plus_gt_ace":
            edge_in = torch.cat([d, g_topo.edata["e_1_true"]], dim=-1)
        else:
            edge_in = d
        edge_feats = self.edge_embedding(edge_in)

        for conv in self.conv_layers:
            scalars, vecs = conv(
                g_topo,
                scalar_feats=scalars,
                coord_feats=positions,
                vec_feats=vecs,
                edge_feats=edge_feats,
                x_diff=x_diff,
                d=d,
            )

        batch_size = batch_num_nodes.shape[0]
        pooled = torch.zeros(
            batch_size, scalars.shape[-1], device=scalars.device, dtype=scalars.dtype
        )
        pooled = pooled.scatter_add(
            0, node_batch_idx.unsqueeze(-1).expand_as(scalars), scalars
        )
        pooled = pooled / batch_num_nodes.clamp(min=1).unsqueeze(-1).to(pooled.dtype)
        return _finalize_energy(self.energy_head(pooled), self.n_energy_heads)


def _gvp_conv(
    scalar_size: int,
    vector_size: int,
    edge_feat_size: int,
    *,
    n_cp_feats: int,
    n_message_gvps: int,
    n_update_gvps: int,
    message_norm: str,
    rbf_dmax: float,
    rbf_dim: int,
    dropout: float,
) -> GVPConv:
    return GVPConv(
        scalar_size=scalar_size,
        vector_size=vector_size,
        n_cp_feats=n_cp_feats,
        edge_feat_size=edge_feat_size,
        n_message_gvps=n_message_gvps,
        n_update_gvps=n_update_gvps,
        message_norm=message_norm,
        rbf_dmax=rbf_dmax,
        rbf_dim=rbf_dim,
        dropout=dropout,
    )


class IndependentDenoiserLossNet(nn.Module):
    """One full denoiser per constraint. Pair geometry is computed once.

    Learned embeddings stay per head. Only the parameter-free topology,
    direction vectors, and RBF are shared across the heads.
    """

    def __init__(self, head_order: Sequence[str], **denoiser_kwargs):
        super().__init__()
        self.head_order = tuple(str(name) for name in head_order)
        if len(self.head_order) < 2:
            raise ValueError("independent trunk requires at least 2 heads.")
        child_kwargs = dict(denoiser_kwargs)
        child_kwargs["n_energy_heads"] = 1
        self.nets = nn.ModuleDict({
            name: DenoiserMolLossNet(**child_kwargs) for name in self.head_order
        })
        ref = self.nets[self.head_order[0]]
        for name in self.head_order[1:]:
            other = self.nets[name]
            if (other.rbf_dmax, other.rbf_dim) != (ref.rbf_dmax, ref.rbf_dim):
                raise ValueError("independent heads must share RBF settings.")
        self.trunk_mode = "independent"
        self.n_energy_heads = len(self.head_order)

    def forward(
        self,
        positions: torch.Tensor,
        node_batch_idx: torch.Tensor,
        batch_num_nodes: torch.Tensor,
        atom_types: Optional[torch.Tensor] = None,
        charges: Optional[torch.Tensor] = None,
        g: Optional[dgl.DGLGraph] = None,
        topology: str = "complete",
        geom: Optional[Tuple[dgl.DGLGraph, torch.Tensor, torch.Tensor]] = None,
    ) -> torch.Tensor:
        if geom is None:
            if g is None:
                raise ValueError("IndependentDenoiserLossNet requires the DGL graph g")
            ref = self.nets[self.head_order[0]]
            g_topo = select_topology_graph(g, topology)
            x_diff, d = ref._precompute_distances(g_topo, positions)
            geom = (g_topo, x_diff, d)
        energies = [
            self.nets[name](
                positions,
                node_batch_idx,
                batch_num_nodes,
                atom_types=atom_types,
                charges=charges,
                g=g,
                topology=topology,
                geom=geom,
            )
            for name in self.head_order
        ]
        return torch.stack(energies, dim=-1)


class _DenoiserEnergyBranch(nn.Module):
    """Per-head tail: narrower scalars, unchanged vector channels, own pooling."""

    def __init__(
        self,
        in_scalars: int,
        branch_scalars: int,
        n_vec_channels: int,
        edge_feat_size: int,
        depth: int,
        gvp_kwargs: dict,
    ):
        super().__init__()
        if branch_scalars == in_scalars:
            self.proj = nn.Identity()
        else:
            self.proj = nn.Linear(in_scalars, branch_scalars)
        self.convs = nn.ModuleList([
            _gvp_conv(
                branch_scalars,
                n_vec_channels,
                edge_feat_size,
                **gvp_kwargs,
            )
            for _ in range(depth)
        ])
        self.head = nn.Sequential(
            nn.Linear(branch_scalars, branch_scalars),
            nn.SiLU(),
            nn.Linear(branch_scalars, 1),
        )

    def forward(
        self,
        g_topo: dgl.DGLGraph,
        scalars: torch.Tensor,
        vecs: torch.Tensor,
        positions: torch.Tensor,
        edge_feats: torch.Tensor,
        x_diff: torch.Tensor,
        d: torch.Tensor,
        node_batch_idx: torch.Tensor,
        batch_num_nodes: torch.Tensor,
    ) -> torch.Tensor:
        scalars = self.proj(scalars)
        # Each head owns its vector state. GVP reads these tensors through the graph.
        vecs = vecs.clone()
        for conv in self.convs:
            scalars, vecs = conv(
                g_topo,
                scalar_feats=scalars,
                coord_feats=positions,
                vec_feats=vecs,
                edge_feats=edge_feats,
                x_diff=x_diff,
                d=d,
            )
        batch_size = batch_num_nodes.shape[0]
        pooled = torch.zeros(
            batch_size, scalars.shape[-1], device=scalars.device, dtype=scalars.dtype
        )
        pooled = pooled.scatter_add(
            0, node_batch_idx.unsqueeze(-1).expand_as(scalars), scalars
        )
        pooled = pooled / batch_num_nodes.clamp(min=1).unsqueeze(-1).to(pooled.dtype)
        return self.head(pooled).squeeze(-1)


class BranchedDenoiserLossNet(nn.Module):
    """Shared early GVP layers, then one GVP tail per constraint.

    Vector channels are not projected at the split, so the branch keeps the
    trunk's rotation behavior. Only scalar width changes.
    """

    def __init__(
        self,
        head_order: Sequence[str],
        *,
        branch_depth: int = 2,
        branch_scalar_size: int = 64,
        input_mode: str = "coords_plus_gt_ace",
        n_atom_types: int = 10,
        n_charges: int = 6,
        n_bond_types: int = 4,
        n_hidden_scalars: int = 128,
        n_hidden_edge_feats: int = 64,
        n_vec_channels: int = 16,
        n_layers: int = 4,
        n_message_gvps: int = 3,
        n_update_gvps: int = 3,
        n_cp_feats: int = 0,
        rbf_dmax: float = 10.0,
        rbf_dim: int = 16,
        dropout: float = 0.0,
        message_norm: str = "sum",
        **unused,
    ):
        super().__init__()
        del unused
        depth = int(branch_depth)
        n_layers = int(n_layers)
        if not 1 <= depth < n_layers:
            raise ValueError(
                f"branch_depth must satisfy 1 <= branch_depth < n_layers ({n_layers}), "
                f"got {branch_depth}."
            )
        self.head_order = tuple(str(name) for name in head_order)
        if len(self.head_order) < 2:
            raise ValueError("branched trunk requires at least 2 heads.")
        self.trunk_mode = "branched"
        self.n_energy_heads = len(self.head_order)
        self.input_mode = input_mode
        self.n_vec_channels = int(n_vec_channels)
        self.rbf_dmax = float(rbf_dmax)
        self.rbf_dim = int(rbf_dim)
        self.n_bond_types = int(n_bond_types)
        self.branch_depth = depth
        self.shared_depth = n_layers - depth
        self.branch_scalar_size = int(branch_scalar_size)
        if self.branch_scalar_size < 1:
            raise ValueError("branch_scalar_size must be >= 1.")

        if input_mode == "coords_only":
            node_in = 1
        else:
            node_in = n_atom_types + n_charges

        self.scalar_embedding = nn.Sequential(
            nn.Linear(node_in, n_hidden_scalars),
            nn.SiLU(),
            nn.Linear(n_hidden_scalars, n_hidden_scalars),
            nn.SiLU(),
            nn.LayerNorm(n_hidden_scalars),
        )
        edge_in = rbf_dim + (n_bond_types if input_mode == "coords_plus_gt_ace" else 0)
        self.edge_embedding = nn.Sequential(
            nn.Linear(edge_in, n_hidden_edge_feats),
            nn.SiLU(),
            nn.Linear(n_hidden_edge_feats, n_hidden_edge_feats),
            nn.SiLU(),
            nn.LayerNorm(n_hidden_edge_feats),
        )
        gvp_kwargs = dict(
            n_cp_feats=n_cp_feats,
            n_message_gvps=n_message_gvps,
            n_update_gvps=n_update_gvps,
            message_norm=message_norm,
            rbf_dmax=rbf_dmax,
            rbf_dim=rbf_dim,
            dropout=dropout,
        )
        self.shared_layers = nn.ModuleList([
            _gvp_conv(
                n_hidden_scalars,
                self.n_vec_channels,
                n_hidden_edge_feats,
                **gvp_kwargs,
            )
            for _ in range(self.shared_depth)
        ])
        self.branches = nn.ModuleDict({
            name: _DenoiserEnergyBranch(
                n_hidden_scalars,
                self.branch_scalar_size,
                self.n_vec_channels,
                n_hidden_edge_feats,
                self.branch_depth,
                gvp_kwargs,
            )
            for name in self.head_order
        })

    def _precompute_distances(self, g: dgl.DGLGraph, positions: torch.Tensor):
        with g.local_scope():
            g.ndata["x_d"] = positions
            g.apply_edges(fn.u_sub_v("x_d", "x_d", "x_diff"))
            dij = _norm_no_nan(g.edata["x_diff"], keepdims=True) + 1e-8
            x_diff = g.edata["x_diff"] / dij
            d = _rbf(dij.squeeze(1), D_max=self.rbf_dmax, D_count=self.rbf_dim)
        return x_diff, d

    def forward(
        self,
        positions: torch.Tensor,
        node_batch_idx: torch.Tensor,
        batch_num_nodes: torch.Tensor,
        atom_types: Optional[torch.Tensor] = None,
        charges: Optional[torch.Tensor] = None,
        g: Optional[dgl.DGLGraph] = None,
        topology: str = "complete",
        geom: Optional[Tuple[dgl.DGLGraph, torch.Tensor, torch.Tensor]] = None,
    ) -> torch.Tensor:
        if g is None and geom is None:
            raise ValueError("BranchedDenoiserLossNet requires the DGL graph g")
        if geom is None:
            g_topo = select_topology_graph(g, topology)
            x_diff, d = self._precompute_distances(g_topo, positions)
        else:
            g_topo, x_diff, d = geom

        if self.input_mode == "coords_only":
            node_in = torch.ones(positions.shape[0], 1, device=positions.device, dtype=positions.dtype)
        else:
            if atom_types is None or charges is None:
                raise ValueError("coords_plus_gt_ace requires atom_types and charges")
            node_in = torch.cat([atom_types, charges], dim=-1)

        scalars = self.scalar_embedding(node_in)
        vecs = torch.zeros(
            positions.shape[0], self.n_vec_channels, 3,
            device=positions.device, dtype=positions.dtype,
        )
        if self.input_mode == "coords_plus_gt_ace":
            edge_in = torch.cat([d, g_topo.edata["e_1_true"]], dim=-1)
        else:
            edge_in = d
        edge_feats = self.edge_embedding(edge_in)
        for conv in self.shared_layers:
            scalars, vecs = conv(
                g_topo,
                scalar_feats=scalars,
                coord_feats=positions,
                vec_feats=vecs,
                edge_feats=edge_feats,
                x_diff=x_diff,
                d=d,
            )
        energies = [
            self.branches[name](
                g_topo,
                scalars,
                vecs,
                positions,
                edge_feats,
                x_diff,
                d,
                node_batch_idx,
                batch_num_nodes,
            )
            for name in self.head_order
        ]
        return torch.stack(energies, dim=-1)
