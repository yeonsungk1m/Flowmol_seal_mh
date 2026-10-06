"""Losses that train the SEAL loss-net, and the energy reward fed to the task-net.

Single head (Δ from ``margin.scalar`` or ``margin.delta_compose``):
  margin, hinge (default): relu(ratio * Δ - E(pred) + E(gt))
  margin, cali:            hinge + cali_beta * relu(gap - ratio * Δ),  gap = E(pred) - E(gt)
  regression:              E(gt)^2 + (E(pred) - Δ)^2

Multi head (Δ_k from ``margin.multihead``), per head k:
  L_k = mean_i relu(ratio * v_k / s_k - E_k(pred) + E_k(gt))
  L   = sum_k w_k^loss * L_k
Task reward: sum_k w_k^pose * E_k(pred). Both weight sets may be set by head confidence.

Gold-anchor negatives add the same margin between gold and each negative.
"""

from __future__ import annotations

from typing import Dict, Optional, Sequence, Tuple

import dgl
import torch

from lossnet.margin.geom_metrics import GeometryIndex
from lossnet.margin.multihead import DEFAULT_HEAD_ORDER, multihead_raw_margins
from lossnet.margin.rmse import rmse_per_negative
from lossnet.margin.scalar import ScalarDelta

VALID_TRAIN_MODES = ("margin", "regression")
VALID_BASE_MODES = ("hinge", "cali")


def _check_base_mode(base_mode: str) -> str:
    mode = str(base_mode).lower()
    if mode not in VALID_BASE_MODES:
        raise ValueError(f"base_mode must be one of {VALID_BASE_MODES}, got {base_mode!r}")
    return mode


class SingleHeadLoss:
    """Single-head loss-net loss with configurable Δ and objective."""

    def __init__(
        self,
        delta: ScalarDelta,
        train_mode: str = "margin",
        margin_ratio: float = 1.0,
        base_mode: str = "hinge",
        cali_beta: float = 1.0,
    ):
        self.delta = delta
        self.train_mode = str(train_mode).lower()
        if self.train_mode not in VALID_TRAIN_MODES:
            hint = ""
            if self.train_mode in VALID_BASE_MODES:
                hint = (
                    f" '{train_mode}' is a base_mode; "
                    "use train_mode=margin and base_mode=hinge|cali."
                )
            raise ValueError(
                f"train_mode must be one of {VALID_TRAIN_MODES}, got {train_mode!r}.{hint}"
            )
        self.margin_ratio = float(margin_ratio)
        self.base_mode = _check_base_mode(base_mode)
        self.cali_beta = float(cali_beta)
        self.last_stats: Dict[str, float] = {}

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
        delta, stats = self.delta(
            x_hat, x_gt, node_batch_idx, batch_num_nodes, g=g,
            epoch_exact=epoch_exact, delta_override=delta_override, node_mask=node_mask,
        )
        gap = energy_hat - energy_gt
        stats.update({
            "e_hat": float(energy_hat.mean().detach()),
            "e_gt": float(energy_gt.mean().detach()),
            "gap": float(gap.mean().detach()),
        })

        if self.train_mode == "regression":
            loss_per = energy_gt.square() + (energy_hat - delta).square()
            stats["reg_gt"] = float(energy_gt.square().mean().detach())
            stats["reg_pred"] = float((energy_hat - delta).square().mean().detach())
            out = loss_per.mean()
        elif self.margin_ratio < 0:
            # margin_ratio < 0 keeps the old "maximize gap" objective.
            under = -gap
            stats["hinge"] = float(under.mean().detach())
            out = under.mean()
        else:
            target = self.margin_ratio * delta
            under = torch.relu(target - gap)
            stats["hinge"] = float(under.mean().detach())
            if self.base_mode == "cali":
                over = torch.relu(gap - target)
                stats["cali_over"] = float(over.mean().detach())
                out = (under + self.cali_beta * over).mean()
            else:
                out = under.mean()
        self.last_stats = stats
        return out


class MultiHeadLoss:
    """Per-head margin ranking for a multi-head loss-net. No delta mixing."""

    def __init__(
        self,
        head_order: Sequence[str] = DEFAULT_HEAD_ORDER,
        margin_scales: Optional[Sequence[float]] = None,
        head_loss_weights: Optional[Sequence[float]] = None,
        margin_ratio: float = 1.0,
        base_mode: str = "hinge",
        cali_beta: float = 1.0,
        gt_energy_anchor_weight: float = 0.0,
        dihedral_sin_threshold: float = 0.1,
    ):
        self.head_order = tuple(head_order)
        h = len(self.head_order)
        self.margin_scales = tuple(
            float(s) for s in (margin_scales if margin_scales is not None else [1.0] * h)
        )
        self.head_loss_weights = tuple(
            float(w) for w in (head_loss_weights if head_loss_weights is not None else [1.0] * h)
        )
        if len(self.margin_scales) != h or len(self.head_loss_weights) != h:
            raise ValueError(f"margin scales / head loss weights must have length {h}.")
        if any(s <= 0 for s in self.margin_scales):
            raise ValueError("margin scales must be strictly positive.")
        self.margin_ratio = float(margin_ratio)
        self.base_mode = _check_base_mode(base_mode)
        self.cali_beta = float(cali_beta)
        self.gt_energy_anchor_weight = float(gt_energy_anchor_weight)
        self.dihedral_sin_threshold = float(dihedral_sin_threshold)
        self.last_stats: Dict[str, float] = {}

    def __call__(
        self,
        positions: torch.Tensor,
        positions_gold: torch.Tensor,
        energy_hat: torch.Tensor,     # (B, H)
        energy_gt: torch.Tensor,      # (B, H)
        node_batch_idx: torch.Tensor,
        batch_num_nodes: torch.Tensor,
        geom_index: Optional[GeometryIndex],
        node_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        h = len(self.head_order)
        if energy_hat.dim() != 2 or energy_hat.size(-1) != h:
            raise ValueError(
                f"multi-head energy must be (B, {h}), got {tuple(energy_hat.shape)}"
            )
        v = multihead_raw_margins(
            positions, positions_gold, node_batch_idx, batch_num_nodes,
            geom_index, self.head_order, self.dihedral_sin_threshold,
            node_mask=node_mask,
        ).detach()
        scales = energy_hat.new_tensor(self.margin_scales).view(1, -1)
        d = self.margin_ratio * v / scales
        gap = energy_hat - energy_gt
        under = torch.relu(d - gap)
        terms = under
        if self.base_mode == "cali":
            terms = under + self.cali_beta * torch.relu(gap - d)
        loss_k = terms.mean(dim=0)  # (H,)
        weights = energy_hat.new_tensor(self.head_loss_weights)
        loss = (weights * loss_k).sum()
        if self.gt_energy_anchor_weight > 0.0:
            loss = loss + self.gt_energy_anchor_weight * energy_gt.square().mean()

        with torch.no_grad():
            stats: Dict[str, float] = {}
            for i, name in enumerate(self.head_order):
                stats[f"mh_v_{name}"] = float(v[:, i].mean())
                stats[f"mh_hinge_{name}"] = float(under[:, i].mean())
                stats[f"mh_egap_{name}"] = float(gap[:, i].mean())
            self.last_stats = stats
        return loss


def multihead_pose_energy(
    energy_pred: torch.Tensor,          # (B, H)
    pose_head_weights: Sequence[float],
) -> torch.Tensor:
    """Per-sample weighted head energy for the task update. Returns (B,)."""
    h = energy_pred.size(-1)
    if len(pose_head_weights) != h:
        raise ValueError(f"pose head weights must have length {h}.")
    w = energy_pred.new_tensor([float(x) for x in pose_head_weights]).view(1, -1)
    return (w * energy_pred).sum(dim=-1)


def gold_anchor_loss(
    energy_neg: torch.Tensor,
    energy_gt: torch.Tensor,
    neg: torch.Tensor,
    x_gt: torch.Tensor,
    node_batch_idx: torch.Tensor,
    batch_num_nodes: torch.Tensor,
    margin_ratio: float,
    margin_alpha: float,
    base_mode: str,
    cali_beta: float,
    node_mask: Optional[torch.Tensor] = None,
    delta: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Gold-anchor margin over K negatives. ``energy_*`` keep grad; geometry is the target.

    ``delta`` is (B, K). When omitted, target is ``margin_alpha * RMSE``.
    Pass a composed (rmse+bond+dihedral) delta to match the pred-gold term.
    """
    if delta is None:
        delta = margin_alpha * rmse_per_negative(
            neg, x_gt, node_batch_idx, batch_num_nodes, node_mask=node_mask
        )
    e_gold = energy_gt.reshape(-1, 1)
    gap_live = energy_neg - e_gold
    target = float(margin_ratio) * delta.detach()
    under = torch.relu(target - gap_live)
    mode = _check_base_mode(base_mode)
    if mode == "cali":
        over = torch.relu(gap_live - target)
        terms = under + float(cali_beta) * over
        cali_over = float(over.mean().detach())
    else:
        terms = under
        cali_over = 0.0
    stats = {
        "neg_k": float(energy_neg.shape[1]),
        "neg_hinge": float(under.mean().detach()),
        "neg_e_gap": float(gap_live.detach().mean()),
        "neg_cali_over": cali_over,
    }
    return terms.mean(), stats


def regression_negatives_loss(
    energy_neg: torch.Tensor,
    energy_gt: torch.Tensor,
    neg: torch.Tensor,
    x_gt: torch.Tensor,
    node_batch_idx: torch.Tensor,
    batch_num_nodes: torch.Tensor,
    margin_alpha: float,
    node_mask: Optional[torch.Tensor] = None,
    delta: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """(E(neg) - Δ(gt, neg))^2. Default Δ is α * RMSE."""
    if delta is None:
        delta = margin_alpha * rmse_per_negative(
            neg, x_gt, node_batch_idx, batch_num_nodes, node_mask=node_mask
        )
    terms = (energy_neg - delta.detach()).square()
    e_gap = energy_neg.detach() - energy_gt.detach().reshape(-1, 1)
    stats = {
        "neg_k": float(energy_neg.shape[1]),
        "neg_hinge": float(terms.mean().detach()),
        "neg_e_gap": float(e_gap.mean()),
        "neg_cali_over": 0.0,
    }
    return terms.mean(), stats


def multihead_gold_anchor_loss(
    energy_neg: torch.Tensor,           # (B, K, H)
    energy_gt: torch.Tensor,            # (B, H)
    neg_positions: torch.Tensor,        # (K, N, 3)
    positions_gold: torch.Tensor,       # (N, 3)
    node_batch_idx: torch.Tensor,
    batch_num_nodes: torch.Tensor,
    geom_index: Optional[GeometryIndex],
    head_order: Sequence[str],
    margin_scales: Sequence[float],
    head_loss_weights: Sequence[float],
    margin_ratio: float,
    base_mode: str = "hinge",
    cali_beta: float = 1.0,
    dihedral_sin_threshold: float = 0.1,
    node_mask: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Gold-anchor margin per head over K negatives. Geometry deltas are the target."""
    b, k, h = energy_neg.shape
    if k == 0:
        return energy_neg.new_zeros(()), {}
    v = torch.stack([
        multihead_raw_margins(
            neg_positions[i], positions_gold, node_batch_idx, batch_num_nodes,
            geom_index, head_order, dihedral_sin_threshold, node_mask=node_mask,
        )
        for i in range(k)
    ], dim=1).detach()  # (B, K, H)
    scales = energy_neg.new_tensor(list(margin_scales)).view(1, 1, h)
    d = float(margin_ratio) * v / scales
    gap = energy_neg - energy_gt.unsqueeze(1)  # E(neg) - E(gt)
    under = torch.relu(d - gap)
    terms = under
    if _check_base_mode(base_mode) == "cali":
        terms = under + float(cali_beta) * torch.relu(gap - d)
    loss_k = terms.mean(dim=(0, 1))  # (H,)
    weights = energy_neg.new_tensor(list(head_loss_weights))
    loss = (weights * loss_k).sum()
    stats = {"mh_neg_k": float(k)}
    with torch.no_grad():
        for i, name in enumerate(head_order):
            stats[f"mh_neg_hinge_{name}"] = float(under[..., i].mean())
    return loss, stats
