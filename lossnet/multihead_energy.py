"""Multihead energy for the SEAL loss net: one energy per geometry term.

Heads are named ``rmse`` / ``bond`` / ``dihedral`` (configurable). Unlike the
scalar path, the term deltas are never mixed into one number; each head is ranked
against its own delta and the heads are combined only by weights.

Loss-net (energy) update, per head k:
  d_k = v_k / s_k
  L_k = mean_i relu(d_k - E_k(pred) + E_k(gt))
  L   = sum_k w_k^loss * L_k

Task (flow) update reward:
  reward = mean_i sum_k w_k^pose * E_k(pred)

Both weight sets default to 1 and may be overwritten each epoch by confidence.
"""

from __future__ import annotations

from typing import Dict, Optional, Sequence, Tuple

import torch

from lossnet.margin.delta_compose import compute_delta_terms
from lossnet.margin.geom_metrics import GeometryIndex

DEFAULT_HEAD_ORDER = ("rmse", "bond", "dihedral")


def multihead_raw_margins(
    positions: torch.Tensor,
    positions_gold: torch.Tensor,
    node_batch_idx: torch.Tensor,
    batch_num_nodes: torch.Tensor,
    geom_index: Optional[GeometryIndex],
    head_order: Sequence[str] = DEFAULT_HEAD_ORDER,
    dihedral_sin_threshold: float = 0.1,
    node_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Per-sample geometry violations stacked as (B, H) in ``head_order``."""
    terms = compute_delta_terms(
        positions,
        positions_gold,
        node_batch_idx,
        batch_num_nodes,
        geom_index,
        terms=head_order,
        dihedral_sin_threshold=dihedral_sin_threshold,
        node_mask=node_mask,
    )
    return torch.stack([terms[name] for name in head_order], dim=-1)


class MultiheadMarginLoss:
    """Per-head margin ranking for a multihead energy net. No delta mixing."""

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
            raise ValueError(f"margin_scales / head_loss_weights must have length {h}.")
        if any(s <= 0 for s in self.margin_scales):
            raise ValueError("margin_scales must be strictly positive.")
        self.margin_ratio = float(margin_ratio)
        self.base_mode = str(base_mode).lower()
        if self.base_mode not in ("hinge", "cali"):
            raise ValueError(f"base_mode must be hinge or cali, got {base_mode!r}")
        self.cali_beta = float(cali_beta)
        self.gt_energy_anchor_weight = float(gt_energy_anchor_weight)
        self.dihedral_sin_threshold = float(dihedral_sin_threshold)
        self.last_stats: Dict[str, float] = {}

    def _scales(self, ref: torch.Tensor) -> torch.Tensor:
        return ref.new_tensor(self.margin_scales).view(1, -1)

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
                f"multihead energy must be (B, {h}), got {tuple(energy_hat.shape)}"
            )
        v = multihead_raw_margins(
            positions, positions_gold, node_batch_idx, batch_num_nodes,
            geom_index, self.head_order, self.dihedral_sin_threshold,
            node_mask=node_mask,
        ).detach()
        d = self.margin_ratio * v / self._scales(energy_hat)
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
        raise ValueError(f"pose_head_weights must have length {h}.")
    w = energy_pred.new_tensor([float(x) for x in pose_head_weights]).view(1, -1)
    return (w * energy_pred).sum(dim=-1)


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
    # v_k per negative: (B, K, H)
    v_list = []
    for i in range(k):
        v_list.append(
            multihead_raw_margins(
                neg_positions[i], positions_gold, node_batch_idx, batch_num_nodes,
                geom_index, head_order, dihedral_sin_threshold,
                node_mask=node_mask,
            )
        )
    v = torch.stack(v_list, dim=1).detach()  # (B, K, H)
    scales = energy_neg.new_tensor(list(margin_scales)).view(1, 1, h)
    d = float(margin_ratio) * v / scales
    gap = energy_neg - energy_gt.unsqueeze(1)  # E(neg) - E(gt)
    under = torch.relu(d - gap)
    terms = under
    if str(base_mode).lower() == "cali":
        terms = under + float(cali_beta) * torch.relu(gap - d)
    loss_k = terms.mean(dim=(0, 1))  # (H,)
    weights = energy_neg.new_tensor(list(head_loss_weights))
    loss = (weights * loss_k).sum()
    stats = {"mh_neg_k": float(k)}
    with torch.no_grad():
        for i, name in enumerate(head_order):
            stats[f"mh_neg_hinge_{name}"] = float(under[..., i].mean())
    return loss, stats
