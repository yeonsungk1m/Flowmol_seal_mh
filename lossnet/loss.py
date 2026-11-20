"""Losses that train the SEAL loss-net, and the energy reward fed to the task-net.

Single head: ``MarginRMSELoss`` (Δ = RMSE / MMFF excess, or a composed delta).
Multi head: ``MultiheadMarginLoss`` and the rest of this docstring.
Gold-anchor negatives: ``gold_anchor_loss`` / ``regression_negatives_loss`` /
``multihead_gold_anchor_loss``.

Heads are named ``rmse`` / ``bond`` / ``dihedral`` (configurable). Unlike the
scalar path, the term deltas are never mixed into one number; each head is ranked
against its own delta and the heads are combined only by weights.

Loss-net (energy) update, per head k. ``train_mode`` matches the scalar loss:
  t_k = v_k / s_k
  margin:     L_k = mean_i relu(margin_ratio * t_k - E_k(pred) + E_k(gt))
  regression: L_k = mean_i [ E_k(gt)^2 + (E_k(pred) - t_k)^2 ]
  L = sum_k w_k^loss * L_k

s_k (``scale_mode``):
  running_mean (default): EMA of the per-batch mean of v_k, seeded from the first
    training batch and frozen outside training, as in ``DeltaComposer``.
  fixed: the constant ``margin_scales``.

Task (flow) update reward:
  reward = mean_i sum_k w_k^pose * E_k(pred)

Both weight sets default to 1 and may be overwritten each epoch by confidence.
"""

from __future__ import annotations

from typing import Dict, Optional, Sequence, Tuple

import dgl
import torch
from torch import nn

from lossnet.margin.geom_metrics import GeometryIndex
from lossnet.margin.multihead import DEFAULT_HEAD_ORDER, multihead_raw_margins
from lossnet.margin.rmse import molecule_rmse, rmse_per_negative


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
        from lossnet.margin.ff_margin import mmff_energies_batch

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


class MultiheadMarginLoss(nn.Module):
    """Per-head margin ranking for a multihead energy net. No delta mixing."""

    def __init__(
        self,
        head_order: Sequence[str] = DEFAULT_HEAD_ORDER,
        margin_scales: Optional[Sequence[float]] = None,
        head_loss_weights: Optional[Sequence[float]] = None,
        margin_ratio: float = 1.0,
        train_mode: str = "margin",
        base_mode: str = "hinge",
        cali_beta: float = 1.0,
        gt_energy_anchor_weight: float = 0.0,
        dihedral_sin_threshold: float = 0.1,
        scale_mode: str = "running_mean",
        scale_momentum: float = 0.99,
        scale_floor: float = 1e-3,
    ):
        super().__init__()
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
        self.train_mode = str(train_mode).lower()
        if self.train_mode not in ("margin", "regression"):
            raise ValueError(
                f"train_mode must be margin or regression, got {train_mode!r}"
            )
        self.base_mode = str(base_mode).lower()
        if self.base_mode not in ("hinge", "cali"):
            raise ValueError(f"base_mode must be hinge or cali, got {base_mode!r}")
        self.cali_beta = float(cali_beta)
        self.gt_energy_anchor_weight = float(gt_energy_anchor_weight)
        self.dihedral_sin_threshold = float(dihedral_sin_threshold)
        self.scale_mode = str(scale_mode).lower()
        if self.scale_mode not in ("running_mean", "fixed"):
            raise ValueError(
                f"scale_mode must be running_mean or fixed, got {scale_mode!r}"
            )
        self.scale_momentum = float(scale_momentum)
        self.scale_floor = float(scale_floor)
        self.register_buffer("running_mean", torch.ones(h))
        self.register_buffer("scale_initialized", torch.zeros(1, dtype=torch.bool))
        self.last_scales: Optional[torch.Tensor] = None
        self.last_stats: Dict[str, float] = {}

    @torch.no_grad()
    def _scales(self, v: torch.Tensor) -> torch.Tensor:
        """(1, H) divisor. Updates the running mean only in training mode."""
        if self.scale_mode == "fixed":
            return v.new_tensor(self.margin_scales).view(1, -1)
        batch_mean = v.float().mean(dim=0).clamp(min=self.scale_floor)
        if self.training:
            if not bool(self.scale_initialized.item()):
                self.running_mean.copy_(batch_mean)
                self.scale_initialized.fill_(True)
            else:
                m = self.scale_momentum
                self.running_mean.mul_(m).add_((1.0 - m) * batch_mean)
        if bool(self.scale_initialized.item()):
            mu = self.running_mean
        else:
            # Before the first training batch (e.g. sanity-check validation).
            mu = batch_mean
        return mu.clamp(min=self.scale_floor).to(v.dtype).view(1, -1)

    def forward(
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
        scales = self._scales(v).to(energy_hat.dtype)
        self.last_scales = scales.view(-1)
        target = v.to(energy_hat.dtype) / scales
        gap = energy_hat - energy_gt
        if self.train_mode == "regression":
            # Same shape as the scalar regression term. margin_ratio is hinge-only.
            terms = energy_gt.square() + (energy_hat - target).square()
            under = terms
        else:
            d = self.margin_ratio * target
            under = torch.relu(d - gap)
            terms = under
            if self.base_mode == "cali":
                terms = under + self.cali_beta * torch.relu(gap - d)
        loss_k = terms.mean(dim=0)  # (H,)
        weights = energy_hat.new_tensor(self.head_loss_weights)
        loss = (weights * loss_k).sum()
        if self.train_mode != "regression" and self.gt_energy_anchor_weight > 0.0:
            loss = loss + self.gt_energy_anchor_weight * energy_gt.square().mean()

        with torch.no_grad():
            stats: Dict[str, float] = {}
            for i, name in enumerate(self.head_order):
                stats[f"mh_v_{name}"] = float(v[:, i].mean())
                stats[f"mh_vpos_{name}"] = float((v[:, i] > 0).float().mean())  # share of nonzero targets
                stats[f"mh_scale_{name}"] = float(scales[0, i])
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
    """Gold-anchor margin. ``energy_*`` keep grad; geometry is the target.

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
    mode = base_mode.lower()
    if mode == "cali":
        over = torch.relu(gap_live - target)
        terms = under + float(cali_beta) * over
        cali_over = float(over.mean().detach())
    elif mode == "hinge":
        terms = under
        cali_over = 0.0
    else:
        raise ValueError(f"base_mode must be hinge or cali, got {base_mode!r}")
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
    """Per (gt, neg) pair: E(gt)^2 + (E(neg) - Δ(gt, neg))^2, averaged over K.

    Same form as the pred-gold regression term. Default Δ is α * RMSE.
    """
    if delta is None:
        delta = margin_alpha * rmse_per_negative(
            neg, x_gt, node_batch_idx, batch_num_nodes, node_mask=node_mask
        )
    terms = energy_gt.reshape(-1, 1).square() + (energy_neg - delta.detach()).square()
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
    train_mode: str = "margin",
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
    scales = torch.as_tensor(
        margin_scales, dtype=energy_neg.dtype, device=energy_neg.device
    ).view(1, 1, h)
    target = v / scales
    gap = energy_neg - energy_gt.unsqueeze(1)  # E(neg) - E(gt)
    if str(train_mode).lower() == "regression":
        terms = energy_gt.unsqueeze(1).square() + (energy_neg - target).square()
        under = terms
    else:
        d = float(margin_ratio) * target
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
