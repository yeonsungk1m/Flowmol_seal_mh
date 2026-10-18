"""SEAL-style energy loss networks for FlowMol.

Energy E(z) is a scalar per molecule (lower = better). Supports:
  - architecture: linear | graphormer | gvpgnn | megalodon (megalodon not connected yet)
  - input_mode: coords_only | coords_plus_gt_ace
  - topology: complete | bonds_only  (graphormer / gvpgnn only)

gvpgnn multi-head trunks (``trunk_mode``, multihead only):
  - shared: one encoder, last linear maps to H energies (default)
  - independent: H full encoders; pair geometry is computed once
  - branched: shared early GVP layers, then one narrower GVP tail per head
"""

from __future__ import annotations

from typing import Optional, Tuple

import dgl
import torch
import torch.nn as nn

from lossnet.graphormer import GraphMolLossNet
from lossnet.gvpgnn import (
    BranchedDenoiserLossNet,
    DenoiserMolLossNet,
    IndependentDenoiserLossNet,
)
from lossnet.linear import LinearMolLossNet


def _parse_head_order(config: dict, n_energy_heads: int) -> Tuple[str, ...]:
    raw = config.get("head_order", ("rmse", "bond", "dihedral"))
    if isinstance(raw, str):
        order = tuple(part.strip() for part in raw.split(",") if part.strip())
    else:
        order = tuple(str(part) for part in raw)
    if len(order) != int(n_energy_heads):
        raise ValueError(
            f"head_order length {len(order)} != n_energy_heads {n_energy_heads}."
        )
    if len(set(order)) != len(order):
        raise ValueError(f"head_order names must be unique, got {order}.")
    return order


def evaluate_pose_batch(
    net: nn.Module,
    g: dgl.DGLGraph,
    poses: torch.Tensor,
    node_batch_idx: torch.Tensor,
    *,
    topology: str,
    atom_types: Optional[torch.Tensor] = None,
    charges: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Run ``net`` on K coordinate copies of one graph. Returns (K, B, ...).

    Topology and node features are repeated. Coordinates are the only thing
    that differs across the K copies. A single pose skips the graph repeat.
    """
    if poses.dim() != 3 or poses.size(-1) != 3:
        raise ValueError(f"poses must be (K, N, 3), got {tuple(poses.shape)}")
    k, n, _ = poses.shape
    if k < 1:
        raise ValueError("poses must contain at least one structure.")
    if node_batch_idx.shape[0] != n:
        raise ValueError(
            f"node_batch_idx length {node_batch_idx.shape[0]} != N {n}."
        )
    batch_size = int(g.batch_size)
    if k == 1:
        energy = net(
            positions=poses[0],
            node_batch_idx=node_batch_idx,
            batch_num_nodes=g.batch_num_nodes(),
            atom_types=atom_types,
            charges=charges,
            g=g,
            topology=topology,
        )
        return energy.unsqueeze(0)

    batched = dgl.batch([g] * k)
    offsets = torch.arange(k, device=poses.device) * batch_size
    idx = node_batch_idx.repeat(k) + offsets.repeat_interleave(n)
    repeated_atoms = None if atom_types is None else atom_types.repeat(k, 1)
    repeated_charges = None if charges is None else charges.repeat(k, 1)
    energy = net(
        positions=poses.reshape(k * n, 3),
        node_batch_idx=idx,
        batch_num_nodes=batched.batch_num_nodes(),
        atom_types=repeated_atoms,
        charges=repeated_charges,
        g=batched,
        topology=topology,
    )
    if energy.dim() == 1:
        return energy.view(k, batch_size)
    return energy.view(k, batch_size, energy.shape[-1])


_LEGACY_ARCHITECTURES = {"graph": "graphormer", "denoiser": "gvpgnn"}


def build_loss_net(config: dict) -> nn.Module:
    architecture = config.get("architecture", "gvpgnn")
    # Checkpoints and configs written before the rename still carry the old keys.
    architecture = _LEGACY_ARCHITECTURES.get(architecture, architecture)
    trunk_mode = str(config.get("trunk_mode", "shared")).lower()
    if trunk_mode not in ("shared", "independent", "branched"):
        raise ValueError(
            f"trunk_mode must be shared, independent, or branched, got {trunk_mode!r}."
        )
    common = dict(
        input_mode=config.get("input_mode", "coords_plus_gt_ace"),
        n_atom_types=config["n_atom_types"],
        n_charges=config.get("n_charges", 6),
        n_bond_types=config.get("n_bond_types", 4),
        d_model=config.get("d_model", 128),
        n_layers=config.get("n_layers", 4),
        n_heads=config.get("n_heads", 4),
        mlp_ratio=config.get("mlp_ratio", 2.0),
        dropout=config.get("dropout", 0.0),
        n_hidden_scalars=config.get("n_hidden_scalars", 128),
        n_hidden_edge_feats=config.get("n_hidden_edge_feats", 64),
        n_vec_channels=config.get("n_vec_channels", 16),
        n_message_gvps=config.get("n_message_gvps", 3),
        n_update_gvps=config.get("n_update_gvps", 3),
        n_cp_feats=config.get("n_cp_feats", 0),
        rbf_dmax=config.get("rbf_dmax", 10.0),
        rbf_dim=config.get("rbf_dim", 16),
        message_norm=config.get("message_norm", "sum"),
        n_energy_heads=config.get("n_energy_heads", 1),
    )
    if trunk_mode != "shared":
        if architecture != "gvpgnn":
            raise ValueError(
                f"trunk_mode={trunk_mode!r} requires architecture=gvpgnn, "
                f"got {architecture!r}."
            )
        n_heads = int(common["n_energy_heads"])
        if n_heads < 2:
            raise ValueError(
                f"trunk_mode={trunk_mode!r} requires loss_head_mode=multihead "
                f"(n_energy_heads >= 2), got {n_heads}."
            )
        head_order = _parse_head_order(config, n_heads)
        if trunk_mode == "independent":
            return IndependentDenoiserLossNet(head_order, **common)
        return BranchedDenoiserLossNet(
            head_order,
            branch_depth=int(config.get("branch_depth", 2)),
            branch_scalar_size=int(config.get("branch_scalar_size", 64)),
            **common,
        )
    if architecture == "linear":
        return LinearMolLossNet(**common)
    if architecture == "graphormer":
        return GraphMolLossNet(**common)
    if architecture == "gvpgnn":
        return DenoiserMolLossNet(**common)
    if architecture == "megalodon":
        raise NotImplementedError("architecture=megalodon is reserved; the Megalodon loss-net is not connected yet.")
    raise ValueError(f"Unknown loss-net architecture: {architecture}")
