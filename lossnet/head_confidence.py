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

``weighting="hedge"`` is a separate path. It does not read the EMA value, prior,
gamma, or clip, and it does not change the functions above. Hedge accumulates
the raw probe accuracy with the multiplicative update and applies that
distribution directly (sum 1, not mean 1). Pose uses ``softmax(s)``; the loss
net uses ``softmax(-s)``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import torch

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


def _softmax(scores: Sequence[float]) -> Tuple[float, ...]:
    """Sum-1 normalization. Shift-invariant, so log-weight centering is safe."""
    if not scores:
        return tuple()
    shift = max(float(s) for s in scores)
    exps = [math.exp(float(s) - shift) for s in scores]
    total = sum(exps)
    return tuple(v / total for v in exps)


class HedgeWeights:
    """Multiplicative Hedge on raw per-head accuracies, with a discount on the past.

    One log-weight vector ``s`` starts at 0, i.e. ``λ = 1/K``. Each accepted
    probe applies ``s ← γ·s - η(1 - c)`` with the raw accuracy ``c``. ``γ = 1`` is the
    original Hedge; ``γ < 1`` lets early probes fade so the weights follow recent ranking
    (s is then -η times a γ-discounted sum of past losses, so η/(1-γ) sets the sensitivity). Pose
    multiplies by ``softmax(s)``. The loss net multiplies by ``softmax(-s)``.
    No EMA, prior, gamma, clip, or mean-1 rescaling. The result sums to 1.
    """

    def __init__(self, n_heads: int, eta: float, order: Sequence[str], gamma: float = 1.0):
        if n_heads < 1:
            raise ValueError("n_heads must be >= 1.")
        if float(eta) < 0.0:
            raise ValueError("eta must be >= 0.")
        names = tuple(str(name) for name in order)
        if len(names) != int(n_heads):
            raise ValueError("Hedge order length must equal n_heads.")
        # gamma = 0 keeps only the latest probe: s = -η(1 - c).
        if not 0.0 <= float(gamma) <= 1.0:
            raise ValueError("gamma must be in [0, 1].")
        self.eta = float(eta)
        self.gamma = float(gamma)
        self.order = names
        self.log_weights = [0.0] * int(n_heads)
        self.num_updates = 0
        self.last_probe_epoch: Optional[int] = None

    def pose_lambda(self) -> Tuple[float, ...]:
        return _softmax(self.log_weights)

    def loss_lambda(self) -> Tuple[float, ...]:
        return _softmax([-s for s in self.log_weights])

    def update(self, accuracies: Sequence[float]) -> None:
        if len(accuracies) != len(self.log_weights):
            raise ValueError("accuracy length does not match head count.")
        for idx, acc in enumerate(accuracies):
            self.log_weights[idx] = self.gamma * self.log_weights[idx] - self.eta * (1.0 - float(acc))
        shift = max(self.log_weights)
        self.log_weights = [value - shift for value in self.log_weights]
        self.num_updates += 1

    def state_dict(self) -> Dict[str, object]:
        return {
            "log_weights": list(self.log_weights),
            "num_updates": int(self.num_updates),
            "eta": float(self.eta),
            "gamma": float(self.gamma),
            "order": list(self.order),
            "last_probe_epoch": self.last_probe_epoch,
        }

    def load_state_dict(self, state: Dict[str, object]) -> None:
        order = state.get("order")
        if tuple(order) != self.order:  # type: ignore[arg-type]
            raise ValueError(
                f"Hedge head order {order!r} != {list(self.order)!r}"
            )
        weights = state.get("log_weights")
        if not isinstance(weights, (list, tuple)) or len(weights) != len(self.log_weights):
            raise ValueError("Hedge log_weights missing or wrong length.")
        loaded = [float(value) for value in weights]
        if any(not math.isfinite(value) for value in loaded):
            raise ValueError("Hedge log_weights must be finite.")
        self.log_weights = loaded
        self.num_updates = int(state.get("num_updates", 0))
        probed = state.get("last_probe_epoch")
        self.last_probe_epoch = int(probed) if probed is not None else None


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


WEIGHTING_REGISTRY: Dict[str, type] = {}


def register_weighting(cls):
    """Add a weighting algorithm. Probe code does not need to change."""
    WEIGHTING_REGISTRY[str(cls.name)] = cls
    return cls


class WeightingAlgorithm:
    """Turn probe accuracies into pose / loss-net head weights.

    New algorithms subclass this, set ``name``, and decorate with
    ``@register_weighting``. Do not edit ``EmaWeighting`` or ``HedgeWeighting``.
    """

    name: str = ""

    def observe(
        self,
        measured: Sequence[float],
        valid_counts: Sequence[float],
        epoch: float,
    ) -> Optional[str]:
        raise NotImplementedError

    def can_apply(self, epoch: float) -> bool:
        raise NotImplementedError

    def pose_weights(self, prior: Sequence[float]) -> Tuple[float, ...]:
        raise NotImplementedError

    def loss_weights(self, prior: Sequence[float]) -> Tuple[float, ...]:
        raise NotImplementedError

    def metrics(self) -> Dict[str, float]:
        return {}

    def state_dict(self) -> Dict[str, object]:
        return {}

    def load_state_dict(self, state: Dict[str, object]) -> None:
        return None


@register_weighting
class EmaWeighting(WeightingAlgorithm):
    """prior * c^γ / (1-c+ε)^γ, mean 1. Same formulas as the original port."""

    name = "ema"

    def __init__(self, cfg: "ConfidenceConfig", n_heads: int, head_order: Sequence[str]):
        self.cfg = cfg
        self.n_heads = int(n_heads)
        self.confidence: Optional[Tuple[float, ...]] = None
        self.measured_epoch: Optional[int] = None

    def observe(
        self,
        measured: Sequence[float],
        valid_counts: Sequence[float],
        epoch: float,
    ) -> Optional[str]:
        vals = [float(v) for v in measured]
        counts = [float(c) for c in valid_counts]
        prev = self.confidence
        m = self.cfg.ema_momentum
        updated: List[float] = []
        for k in range(self.n_heads):
            enough = counts[k] >= self.cfg.min_valid_pairs
            if prev is None:
                updated.append(vals[k] if enough else CHANCE_LEVEL)
            elif enough:
                updated.append(m * prev[k] + (1.0 - m) * vals[k])
            else:
                updated.append(prev[k])
        self.confidence = tuple(updated)
        self.measured_epoch = int(epoch)
        return None

    def can_apply(self, epoch: float) -> bool:
        return self.confidence is not None and float(epoch) >= self.cfg.warmup_epochs

    def pose_weights(self, prior: Sequence[float]) -> Tuple[float, ...]:
        if self.confidence is None:
            return normalize_mean_one(list(prior))
        return pose_weights_from_confidence(
            self.confidence, prior, gamma=self.cfg.gamma
        )

    def loss_weights(self, prior: Sequence[float]) -> Tuple[float, ...]:
        if self.confidence is None:
            return normalize_mean_one(list(prior))
        return loss_weights_from_confidence(
            self.confidence,
            prior,
            gamma=self.cfg.gamma,
            eps=self.cfg.eps,
            clip_min=self.cfg.clip_min,
            clip_max=self.cfg.clip_max,
        )

    def metrics(self) -> Dict[str, float]:
        if self.confidence is None:
            return {}
        return {f"conf_c_{k}": self.confidence[k] for k in range(self.n_heads)}

    def state_dict(self) -> Dict[str, object]:
        return {
            "confidence": list(self.confidence) if self.confidence is not None else None,
            "measured_epoch": self.measured_epoch,
        }

    def load_state_dict(self, state: Dict[str, object]) -> None:
        values = state.get("confidence")
        if values is not None:
            vals = [float(v) for v in values]  # type: ignore[union-attr]
            if len(vals) != self.n_heads:
                raise ValueError(
                    f"EMA confidence length {len(vals)} != {self.n_heads}"
                )
            self.confidence = tuple(vals)
        epoch = state.get("measured_epoch")
        self.measured_epoch = int(epoch) if epoch is not None else None


@register_weighting
class HedgeWeighting(WeightingAlgorithm):
    """Multiplicative Hedge on raw c. Does not read EMA state or mean-1 map."""

    name = "hedge"

    def __init__(self, cfg: "ConfidenceConfig", n_heads: int, head_order: Sequence[str]):
        self.cfg = cfg
        self.n_heads = int(n_heads)
        self.hedge = HedgeWeights(n_heads, cfg.hedge_eta, head_order, gamma=cfg.hedge_gamma)
        self.skip_reason: Optional[str] = None
        self.eta_mismatch = False

    def observe(
        self,
        measured: Sequence[float],
        valid_counts: Sequence[float],
        epoch: float,
    ) -> Optional[str]:
        if float(epoch) < self.cfg.warmup_epochs:
            self.skip_reason = "warmup"
            return self.skip_reason
        accuracies = [float(value) for value in measured]
        counts = [float(count) for count in valid_counts]
        if len(accuracies) != self.n_heads or len(counts) != self.n_heads:
            raise ValueError(
                f"expected {self.n_heads} heads, got {len(accuracies)} accuracies "
                f"and {len(counts)} counts."
            )
        if any(
            (not math.isfinite(acc)) or acc < 0.0 or acc > 1.0 for acc in accuracies
        ):
            self.skip_reason = "invalid_accuracy"
            return self.skip_reason
        if any(count <= 0.0 for count in counts):
            self.skip_reason = "zero_valid_pairs"
            return self.skip_reason
        if any(count < self.cfg.min_valid_pairs for count in counts):
            self.skip_reason = "min_valid_pairs"
            return self.skip_reason
        self.hedge.update(accuracies)
        self.skip_reason = None
        return None

    def can_apply(self, epoch: float) -> bool:
        return self.hedge.num_updates > 0

    def pose_weights(self, prior: Sequence[float]) -> Tuple[float, ...]:
        return self.hedge.pose_lambda()

    def loss_weights(self, prior: Sequence[float]) -> Tuple[float, ...]:
        return self.hedge.loss_lambda()

    def metrics(self) -> Dict[str, float]:
        return {
            "conf_hedge_updates": float(self.hedge.num_updates),
            "conf_hedge_skipped": float(self.skip_reason is not None),
        }

    def state_dict(self) -> Dict[str, object]:
        return self.hedge.state_dict()

    def load_state_dict(self, state: Dict[str, object]) -> None:
        self.hedge.load_state_dict(state)
        self.eta_mismatch = False
        stored_eta = state.get("eta")
        if stored_eta is not None and float(stored_eta) != float(self.hedge.eta):
            self.eta_mismatch = True


def build_weighting(
    cfg: "ConfidenceConfig",
    n_heads: int,
    head_order: Optional[Sequence[str]] = None,
) -> WeightingAlgorithm:
    cls = WEIGHTING_REGISTRY.get(cfg.weighting)
    if cls is None:
        known = ", ".join(sorted(WEIGHTING_REGISTRY))
        raise ValueError(
            f"unknown conf_weighting {cfg.weighting!r}; registered: {known}"
        )
    order = (
        tuple(str(name) for name in head_order)
        if head_order is not None
        else tuple(str(i) for i in range(int(n_heads)))
    )
    return cls(cfg, n_heads, order)


@dataclass
class ConfidenceConfig:
    mode: str = "off"                 # off | pose | loss | both
    enabled: bool = False
    probe_interval: float = 0.5
    warmup_epochs: float = 0.5
    ema_momentum: float = 0.7
    gamma: float = 1.0
    eps: float = 0.05
    clip_min: float = 0.2
    clip_max: float = 2.0
    min_valid_pairs: int = 32
    tie_tol: float = DEFAULT_V_TIE_TOL
    weighting: str = "ema"           # ema | hedge; ema is the historical path
    hedge_eta: float = 0.1
    hedge_gamma: float = 1.0          # discount on past Hedge scores; 1 = original Hedge
    # Dedicated val loader; does not touch limit_val_batches.
    probe_max_batches: int = 64

    def __post_init__(self) -> None:
        self.weighting = str(self.weighting).lower()
        if WEIGHTING_REGISTRY and self.weighting not in WEIGHTING_REGISTRY:
            known = ", ".join(sorted(WEIGHTING_REGISTRY))
            raise ValueError(
                f"weighting must be one of {known}, got {self.weighting!r}"
            )
        if float(self.hedge_eta) < 0.0:
            raise ValueError("hedge_eta must be >= 0.")
        self.hedge_eta = float(self.hedge_eta)
        self.probe_interval = float(self.probe_interval)
        self.warmup_epochs = float(self.warmup_epochs)
        self.probe_max_batches = int(self.probe_max_batches)
        if self.probe_interval <= 0.0:
            raise ValueError("probe_interval must be > 0.")
        if self.warmup_epochs < 0.0:
            raise ValueError("warmup_epochs must be >= 0.")
        if self.enabled and self.probe_max_batches < 1:
            raise ValueError(
                "weight probe requires conf_probe_max_batches >= 1; "
                "the checkpoint validation path is gone."
            )

    @classmethod
    def from_seal_dict(cls, cfg: dict) -> "ConfidenceConfig":
        mode = str(cfg.get("conf_mode", "off")).lower()
        weighting = str(cfg.get("conf_weighting", "ema")).lower()
        return cls(
            mode=mode,
            enabled=mode not in ("off", "none", ""),
            probe_interval=float(cfg.get("conf_probe_interval", 0.5)),
            warmup_epochs=float(cfg.get("conf_warmup_epochs", 0.5)),
            ema_momentum=float(cfg.get("conf_ema_momentum", 0.7)),
            gamma=float(cfg.get("conf_gamma", 1.0)),
            eps=float(cfg.get("conf_eps", 0.05)),
            clip_min=float(cfg.get("conf_clip_min", 0.2)),
            clip_max=float(cfg.get("conf_clip_max", 2.0)),
            min_valid_pairs=int(cfg.get("conf_min_valid_pairs", 32)),
            weighting=weighting,
            hedge_eta=float(cfg.get("conf_hedge_eta", 0.1)),
            hedge_gamma=float(cfg.get("conf_hedge_gamma", 1.0)),
            probe_max_batches=int(cfg.get("conf_probe_max_batches", 64)),
        )

    @property
    def affects_pose(self) -> bool:
        return self.mode in ("pose", "both")

    @property
    def affects_loss(self) -> bool:
        return self.mode in ("loss", "both")


class HeadConfidence:
    """Probe-facing handle. The selected algorithm owns all weight state."""

    def __init__(
        self,
        cfg: ConfidenceConfig,
        n_heads: int,
        head_order: Optional[Sequence[str]] = None,
    ):
        self.cfg = cfg
        self.n_heads = int(n_heads)
        self.algo = build_weighting(cfg, n_heads, head_order)

    def observe(
        self,
        measured: Sequence[float],
        valid_counts: Sequence[float],
        epoch: float,
    ) -> Optional[str]:
        return self.algo.observe(measured, valid_counts, epoch)

    def can_apply(self, epoch: float) -> bool:
        return self.cfg.enabled and self.algo.can_apply(epoch)

    def pose_weights(self, prior: Sequence[float]) -> Tuple[float, ...]:
        if not self.cfg.affects_pose:
            return tuple(float(p) for p in prior)
        return self.algo.pose_weights(prior)

    def loss_weights(self, prior: Sequence[float]) -> Tuple[float, ...]:
        if not self.cfg.affects_loss:
            return tuple(float(p) for p in prior)
        return self.algo.loss_weights(prior)

    def metrics(self) -> Dict[str, float]:
        return self.algo.metrics()

    def state_dict(self) -> Dict[str, object]:
        return {"name": self.cfg.weighting, "algo": self.algo.state_dict()}

    def load_state_dict(self, state: Dict[str, object]) -> None:
        if not isinstance(state, dict):
            raise TypeError("state must be a dict")
        name = state.get("name")
        if name is not None and str(name) != self.cfg.weighting:
            raise ValueError(
                f"checkpoint weighting {name!r} != {self.cfg.weighting!r}"
            )
        blob = state.get("algo", state)
        if isinstance(blob, dict):
            self.algo.load_state_dict(blob)

    # Resume helpers for older checkpoints that stored EMA / Hedge separately.
    @property
    def confidence(self) -> Optional[Tuple[float, ...]]:
        return getattr(self.algo, "confidence", None)

    @property
    def hedge(self) -> Optional[HedgeWeights]:
        return getattr(self.algo, "hedge", None)

    @property
    def hedge_eta_mismatch(self) -> bool:
        return bool(getattr(self.algo, "eta_mismatch", False))
