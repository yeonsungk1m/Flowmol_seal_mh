"""SEAL-style energy loss networks for FlowMol.

Energy E(z) is a scalar per molecule (lower = better). Supports:
  - architecture: linear | graph | denoiser
  - input_mode: coords_only | coords_plus_gt_ace
  - topology: complete | bonds_only  (graph / denoiser only)

Denoiser multi-head trunks (``trunk_mode``, multihead only):
  - shared: one encoder, last linear maps to H energies (default)
  - independent: H full encoders; pair geometry is computed once
  - branched: shared early GVP layers, then one narrower GVP tail per head
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple

import dgl
import dgl.function as fn
import torch
import torch.nn as nn
import torch.nn.functional as F

from flowmol.models.gvp import GVPConv, _norm_no_nan
from flowmol.utils.embedding import _rbf


def molecule_rmse(
    x_hat: torch.Tensor,
    x_gt: torch.Tensor,
    node_batch_idx: torch.Tensor,
    batch_num_nodes: torch.Tensor,
    node_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Per-molecule RMSE over atom coordinates. Returns (B,).

    ``node_mask`` (N,) True=keep. Fake/padding atoms should be False so they
    do not inflate the denominator or the error.
    """
    se = ((x_hat - x_gt) ** 2).sum(dim=-1)  # (N,)
    batch_size = batch_num_nodes.shape[0]
    if node_mask is not None:
        w = node_mask.to(dtype=se.dtype)
        se = se * w
        denom = torch.zeros(batch_size, device=x_hat.device, dtype=se.dtype)
        denom = denom.scatter_add(0, node_batch_idx, w)
    else:
        denom = batch_num_nodes.to(device=x_hat.device, dtype=se.dtype)
    sum_se = torch.zeros(batch_size, device=x_hat.device, dtype=se.dtype)
    sum_se = sum_se.scatter_add(0, node_batch_idx, se)
    return torch.sqrt(sum_se / denom.clamp(min=1))


class MarginRMSELoss:
    """SEAL energy-net loss with configurable Δ and training objective.

    Δ (same as 4D-Humans MARGIN_DELTA_MODE):
      rmse     -> α * RMSE
      ff       -> β * relu(E_ff(pred) - E_ff(gt))   (0 on FF failure)
      rmse_ff  -> α * RMSE + β_eff * relu(...)

    Objective (same as Megalodon EnergyRMSELoss):
      train_mode=margin, base_mode=hinge (default):
        relu(margin_ratio * Δ - E(x_hat) + E(x_gt))
      train_mode=margin, base_mode=cali:
        relu(target - gap) + cali_beta * relu(gap - target)
        where gap = E(x_hat) - E(x_gt), target = margin_ratio * Δ
      train_mode=regression:
        E(x_gt)^2 + (E(x_hat) - Δ)^2
    """

    VALID_DELTA_MODES = ("rmse", "ff", "rmse_ff")
    VALID_TRAIN_MODES = ("margin", "regression")
    VALID_BASE_MODES = ("hinge", "cali")

    def __init__(
        self,
        margin_ratio: float = 1.0,
        delta_mode: str = "rmse",
        margin_alpha: float = 1.0,
        train_mode: str = "margin",
        base_mode: str = "hinge",
        cali_beta: float = 1.0,
        ff_beta: float = 0.0,
        ff_warmup_epochs: float = 1.0,
        ff_fail_rate_disable: float = 0.5,
        ff_fail_min_samples: int = 64,
        atom_type_map: Optional[list] = None,
        fake_atoms: bool = False,
        explicit_aromaticity: bool = False,
    ):
        self.margin_ratio = margin_ratio
        self.delta_mode = str(delta_mode).lower()
        if self.delta_mode not in self.VALID_DELTA_MODES:
            raise ValueError(
                f"delta_mode must be one of {self.VALID_DELTA_MODES}, got {delta_mode!r}"
            )
        self.train_mode = str(train_mode).lower()
        if self.train_mode not in self.VALID_TRAIN_MODES:
            hint = ""
            if self.train_mode in self.VALID_BASE_MODES:
                hint = (
                    f" '{train_mode}' is a margin_base_mode; "
                    "use train_mode=margin and margin_base_mode=hinge|cali."
                )
            raise ValueError(
                f"train_mode must be one of {self.VALID_TRAIN_MODES}, got {train_mode!r}.{hint}"
            )
        self.base_mode = str(base_mode).lower()
        if self.base_mode not in self.VALID_BASE_MODES:
            raise ValueError(
                f"base_mode must be one of {self.VALID_BASE_MODES}, got {base_mode!r}"
            )
        self.margin_alpha = float(margin_alpha)
        self.cali_beta = float(cali_beta)
        self.ff_beta = float(ff_beta)
        self.ff_warmup_epochs = float(ff_warmup_epochs)
        self.ff_fail_rate_disable = float(ff_fail_rate_disable)
        self.ff_fail_min_samples = int(ff_fail_min_samples)
        self.atom_type_map = list(atom_type_map) if atom_type_map is not None else None
        self.fake_atoms = bool(fake_atoms)
        self.explicit_aromaticity = bool(explicit_aromaticity)

        self._gt_ff_cache: Dict[str, Optional[float]] = {}
        self._ff_n_total = 0
        self._ff_n_fail = 0
        self._ff_disabled = False
        self.last_stats: Dict[str, float] = {}

    @property
    def uses_ff(self) -> bool:
        return self.delta_mode in ("ff", "rmse_ff") and not self._ff_disabled

    def _update_fail_stats(self, success: torch.Tensor) -> None:
        n = int(success.numel())
        n_fail = int((~success).sum().item())
        self._ff_n_total += n
        self._ff_n_fail += n_fail
        if (
            self._ff_n_total >= self.ff_fail_min_samples
            and (self._ff_n_fail / max(self._ff_n_total, 1)) > self.ff_fail_rate_disable
        ):
            if not self._ff_disabled:
                print(
                    f"[SEAL margin] disabling FF Δ: fail_rate="
                    f"{self._ff_n_fail / self._ff_n_total:.3f} > {self.ff_fail_rate_disable}"
                )
            self._ff_disabled = True

    def __call__(
        self,
        x_hat: torch.Tensor,
        x_gt: torch.Tensor,
        energy_hat: torch.Tensor,
        energy_gt: torch.Tensor,
        node_batch_idx: torch.Tensor,
        batch_num_nodes: torch.Tensor,
        g: Optional[dgl.DGLGraph] = None,
        epoch_exact: float = 0.0,
        delta_override: Optional[torch.Tensor] = None,
        node_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        from flowmol.models.ff_margin import mmff_energies_batch

        rmse = molecule_rmse(x_hat, x_gt, node_batch_idx, batch_num_nodes, node_mask=node_mask)
        ff_excess = torch.zeros_like(rmse)
        ff_fail_rate = 0.0
        beta_eff = 0.0

        want_ff = self.delta_mode in ("ff", "rmse_ff") and delta_override is None
        past_warmup = epoch_exact >= self.ff_warmup_epochs

        if want_ff and past_warmup and not self._ff_disabled:
            if g is None or self.atom_type_map is None:
                raise ValueError("FF margin delta requires graph g and atom_type_map")
            e_pred, ok_pred = mmff_energies_batch(
                g, x_hat, self.atom_type_map,
                fake_atoms=self.fake_atoms,
                explicit_aromaticity=self.explicit_aromaticity,
                gt_cache=None, use_gt_cache=False,
            )
            e_gt, ok_gt = mmff_energies_batch(
                g, x_gt, self.atom_type_map,
                fake_atoms=self.fake_atoms,
                explicit_aromaticity=self.explicit_aromaticity,
                gt_cache=self._gt_ff_cache, use_gt_cache=True,
            )
            ok = ok_pred & ok_gt
            self._update_fail_stats(ok)
            ff_fail_rate = float((~ok).float().mean().item())
            excess = torch.relu(e_pred - e_gt)
            ff_excess = torch.where(ok, excess, torch.zeros_like(excess))
            if not self._ff_disabled:
                beta_eff = self.ff_beta

        # Assemble Δ
        if delta_override is not None:
            # Composed geometry delta (rmse + bond + dihedral + ...) replaces the FF/RMSE delta.
            delta = delta_override
        elif self.delta_mode == "rmse" or (self.delta_mode == "ff" and beta_eff == 0.0):
            # pure RMSE, or FF-only during warmup / after disable -> RMSE fallback
            delta = self.margin_alpha * rmse
        elif self.delta_mode == "ff":
            delta = beta_eff * ff_excess
        else:  # rmse_ff
            delta = self.margin_alpha * rmse + beta_eff * ff_excess

        gap = energy_hat - energy_gt
        stats = {
            "delta_rmse_mean": float(rmse.mean().item()),
            "delta_ff_excess_mean": float(ff_excess.mean().item()),
            "ff_beta_eff": float(beta_eff),
            "ff_fail_rate": float(ff_fail_rate),
            "ff_fail_rate_cum": float(self._ff_n_fail / max(self._ff_n_total, 1)),
            "ff_disabled": float(self._ff_disabled),
            "gt_ff_cache_size": float(len(self._gt_ff_cache)),
            "rmse": float(rmse.mean().detach()),
            "delta": float(delta.mean().detach()),
            "e_hat": float(energy_hat.mean().detach()),
            "e_gt": float(energy_gt.mean().detach()),
            "gap": float(gap.mean().detach()),
        }

        if self.train_mode == "regression":
            loss_per = energy_gt.square() + (energy_hat - delta).square()
            stats["reg_gt"] = float(energy_gt.square().mean().detach())
            stats["reg_pred"] = float((energy_hat - delta).square().mean().detach())
            self.last_stats = stats
            out = loss_per.mean()
        elif self.margin_ratio < 0:
            # margin: hinge or cali. margin_ratio < 0 keeps the old "maximize gap" hinge.
            under = -gap
            stats["hinge"] = float(under.mean().detach())
            self.last_stats = stats
            out = under.mean()
        else:
            target = self.margin_ratio * delta
            under = torch.relu(target - gap)
            stats["hinge"] = float(under.mean().detach())
            if self.base_mode == "cali":
                over = torch.relu(gap - target)
                stats["cali_over"] = float(over.mean().detach())
                self.last_stats = stats
                out = (under + self.cali_beta * over).mean()
            else:
                self.last_stats = stats
                out = under.mean()
        return out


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


def build_loss_net(config: dict) -> nn.Module:
    architecture = config.get("architecture", "denoiser")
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
        if architecture != "denoiser":
            raise ValueError(
                f"trunk_mode={trunk_mode!r} requires architecture=denoiser, "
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
    if architecture == "graph":
        return GraphMolLossNet(**common)
    if architecture == "denoiser":
        return DenoiserMolLossNet(**common)
    raise ValueError(f"Unknown loss-net architecture: {architecture}")
