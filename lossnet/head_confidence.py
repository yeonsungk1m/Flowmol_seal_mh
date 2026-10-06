"""Confidence-based head weighting for multihead SEAL energy.

Ported from pose_mh (``models/head_confidence.py``); the weight formulas are
identical and domain-agnostic. The only molecule-specific part is how candidate
poses are produced for the probe, which lives in the training loop.

Per head, confidence ``c_k`` is the pairwise ranking accuracy between energy and
geometry violation over a candidate set (pred, negatives, optionally gold):
higher ``c_k`` means head k already ranks structures well.

  pose weight:  prior * c^gamma                       (trust confident heads more)
  loss weight:  prior * (1 - c + eps)^gamma            (train unconfident heads more)

both renormalized to mean 1.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.distributed as dist

CHANCE_LEVEL = 0.5
DEFAULT_V_TIE_TOL = 1e-6


def normalize_mean_one(vals: Sequence[float]) -> Tuple[float, ...]:
    n = len(vals)
    if n == 0:
        return tuple()
    total = float(sum(vals))
    if total <= 0.0:
        return tuple([1.0] * n)
    return tuple(n * float(v) / total for v in vals)


def pose_weights_from_confidence(
    confidence: Sequence[float],
    prior: Sequence[float],
    *,
    gamma: float = 1.0,
) -> Tuple[float, ...]:
    """prior * c^gamma, renormalized to mean 1."""
    if len(confidence) != len(prior):
        raise ValueError("confidence and prior must have the same length.")
    raw = [float(p) * max(float(c), 0.0) ** float(gamma) for c, p in zip(confidence, prior)]
    return normalize_mean_one(raw)


def loss_weights_from_confidence(
    confidence: Sequence[float],
    prior: Sequence[float],
    *,
    gamma: float = 1.0,
    eps: float = 0.05,
    clip_min: float = 0.2,
    clip_max: float = 2.0,
) -> Tuple[float, ...]:
    """prior * (1 - c + eps)^gamma, renormalized, clipped, renormalized."""
    if len(confidence) != len(prior):
        raise ValueError("confidence and prior must have the same length.")
    raw = [
        float(p) * max(1.0 - float(c) + float(eps), 0.0) ** float(gamma)
        for c, p in zip(confidence, prior)
    ]
    normalized = normalize_mean_one(raw)
    clipped = [min(max(w, float(clip_min)), float(clip_max)) for w in normalized]
    return normalize_mean_one(clipped)


def ranking_accuracy(
    energies: torch.Tensor,       # (B, C, H)
    violations: torch.Tensor,     # (B, C, H)
    tie_tol: float = DEFAULT_V_TIE_TOL,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Per-head pairwise accuracy that energy order matches violation order.

    Returns (correct, valid) summed over all candidate pairs and batch samples,
    each shape (H,). A pair is skipped for a head when its violation gap is a tie.
    """
    b, c, h = energies.shape
    ia, ib = torch.triu_indices(c, c, offset=1, device=energies.device)
    de = energies[:, ia, :] - energies[:, ib, :]
    dv = violations[:, ia, :] - violations[:, ib, :]
    tie = dv.abs() <= tie_tol
    agree = (torch.sign(de) == torch.sign(dv)).to(de.dtype)
    score = torch.where(de == 0, torch.full_like(agree, 0.5), agree)
    usable = (~tie).to(score.dtype)
    correct = (score * usable).sum(dim=(0, 1))
    valid = usable.sum(dim=(0, 1))
    return correct, valid


def all_reduce_counts(correct: torch.Tensor, valid: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Sum ranking counts over DDP ranks so every rank derives the same head weights."""
    if dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1:
        packed = torch.stack([correct, valid]).float()
        dist.all_reduce(packed)
        return packed[0], packed[1]
    return correct, valid


@dataclass
class ConfidenceConfig:
    mode: str = "off"                 # off | pose | loss | both
    enabled: bool = False
    probe_interval: int = 3
    warmup_epochs: int = 0
    ema_momentum: float = 0.7
    gamma: float = 1.0
    eps: float = 0.05
    clip_min: float = 0.2
    clip_max: float = 2.0
    min_valid_pairs: int = 32
    tie_tol: float = DEFAULT_V_TIE_TOL

    @classmethod
    def from_config(cls, cfg: Optional[dict]) -> "ConfidenceConfig":
        """Build from the ``seal_config.confidence`` group."""
        cfg = dict(cfg or {})
        mode = cfg.get("mode", "off")
        # YAML reads a bare `off` as False
        mode = "off" if mode in (None, False) else str(mode).lower()
        return cls(
            mode=mode,
            enabled=mode not in ("off", "none", ""),
            probe_interval=int(cfg.get("probe_interval", 3)),
            warmup_epochs=int(cfg.get("warmup_epochs", 0)),
            ema_momentum=float(cfg.get("ema_momentum", 0.7)),
            gamma=float(cfg.get("gamma", 1.0)),
            eps=float(cfg.get("eps", 0.05)),
            clip_min=float(cfg.get("clip_min", 0.2)),
            clip_max=float(cfg.get("clip_max", 2.0)),
            min_valid_pairs=int(cfg.get("min_valid_pairs", 32)),
        )

    @property
    def affects_pose(self) -> bool:
        return self.mode in ("pose", "both")

    @property
    def affects_loss(self) -> bool:
        return self.mode in ("loss", "both")


class HeadConfidence:
    """EMA-tracked per-head ranking accuracy and the weights derived from it."""

    def __init__(self, cfg: ConfidenceConfig, n_heads: int):
        self.cfg = cfg
        self.n_heads = int(n_heads)
        self.confidence: Optional[Tuple[float, ...]] = None
        self.last_measurement: Optional[Dict[str, float]] = None
        self.measured_epoch: Optional[int] = None

    @property
    def has_measurement(self) -> bool:
        return self.confidence is not None

    def should_measure(self, epoch: int) -> bool:
        return self.cfg.enabled and (epoch % max(1, self.cfg.probe_interval) == 0)

    def is_active(self, epoch: int) -> bool:
        return (
            self.cfg.enabled
            and self.has_measurement
            and epoch >= self.cfg.warmup_epochs
        )

    def update_from_counts(
        self,
        correct: torch.Tensor,
        valid: torch.Tensor,
        epoch: int,
    ) -> Dict[str, float]:
        """EMA-update confidence from summed ranking counts. Skips tied heads."""
        measured: List[float] = []
        for k in range(self.n_heads):
            n_valid = float(valid[k].item())
            measured.append(
                float(correct[k].item()) / n_valid if n_valid > 0 else CHANCE_LEVEL
            )
        prev = self.confidence
        m = self.cfg.ema_momentum
        updated: List[float] = []
        for k in range(self.n_heads):
            enough = float(valid[k].item()) >= self.cfg.min_valid_pairs
            if prev is None:
                updated.append(measured[k] if enough else CHANCE_LEVEL)
            elif enough:
                updated.append(m * prev[k] + (1.0 - m) * measured[k])
            else:
                updated.append(prev[k])
        self.confidence = tuple(updated)
        self.measured_epoch = epoch
        self.last_measurement = {"c_measured": measured, "c_ema": list(self.confidence)}
        return {f"conf_c_{k}": updated[k] for k in range(self.n_heads)}

    def pose_weights(self, prior: Sequence[float]) -> Tuple[float, ...]:
        if not self.has_measurement or not self.cfg.affects_pose:
            return normalize_mean_one(list(prior))
        return pose_weights_from_confidence(
            self.confidence, prior, gamma=self.cfg.gamma
        )

    def loss_weights(self, prior: Sequence[float]) -> Tuple[float, ...]:
        if not self.has_measurement or not self.cfg.affects_loss:
            return normalize_mean_one(list(prior))
        return loss_weights_from_confidence(
            self.confidence,
            prior,
            gamma=self.cfg.gamma,
            eps=self.cfg.eps,
            clip_min=self.cfg.clip_min,
            clip_max=self.cfg.clip_max,
        )
