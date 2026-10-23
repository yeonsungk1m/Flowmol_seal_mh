"""Combine geometry deltas into one margin delta (scalar-head path).

Terms live on different scales (RMSE and bond length in Angstrom, dihedral in
radians), so norm/gate/attn divide each term by a running mean
before mixing. The running means are seeded from real batches rather than 1.0;
starting at 1.0 would let the radian term dominate for the first few hundred
steps.

  linear  delta = sum_i w_i * v_i
  norm    delta = sum_i w_i * (v_i / mu_i)
  gate    hats = v / mu; w = softmax(MLP(stopgrad(hats)));   delta = sum w_i * hats_i
  attn    hats = v / mu; w = softmax(SelfAttn(stopgrad(hats))); delta = sum w_i * hats_i
  logsumexp  delta = T * logsumexp([w_i * v_i / T]) (raw terms, as in pose)
             optionally replace v_i with v_i / EMA(v_i) before weighting

Mixer weights see detached inputs, so the mixer shapes the margin target without
being able to shrink it to avoid the hinge.
"""

from __future__ import annotations

from typing import Dict, Optional, Sequence, Tuple
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from lossnet.margin.geom_metrics import GeometryIndex, geometry_terms
from lossnet.margin.rmse import molecule_rmse

VALID_COMBINE_MODES = ("linear", "norm", "gate", "attn", "logsumexp")
VALID_DELTA_TERMS = ("rmse", "bond", "angle", "dihedral", "clash")
DEFAULT_DELTA_TERMS = ("rmse", "bond", "dihedral")


def compute_delta_terms(
    positions: torch.Tensor,
    positions_gold: torch.Tensor,
    node_batch_idx: torch.Tensor,
    batch_num_nodes: torch.Tensor,
    geom_index: Optional[GeometryIndex],
    terms: Sequence[str] = DEFAULT_DELTA_TERMS,
    dihedral_sin_threshold: float = 0.1,
    node_mask: Optional[torch.Tensor] = None,
) -> Dict[str, torch.Tensor]:
    """Named (B,) deltas against gold for the requested terms."""
    out: Dict[str, torch.Tensor] = {}
    geom_names = [t for t in terms if t != "rmse"]
    if "rmse" in terms:
        out["rmse"] = molecule_rmse(
            positions, positions_gold, node_batch_idx, batch_num_nodes,
            node_mask=node_mask,
        )
    if geom_names:
        if geom_index is None:
            raise ValueError(f"geometry terms {geom_names} require a GeometryIndex")
        out.update(
            geometry_terms(
                positions,
                positions_gold,
                geom_index,
                terms=geom_names,
                dihedral_sin_threshold=dihedral_sin_threshold,
            )
        )
    return {name: out[name] for name in terms}


class _GateMixer(nn.Module):
    """MLP over the normalized term vector -> softmax mix weights."""

    def __init__(self, n_terms: int, hidden: int = 32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_terms, hidden),
            nn.SiLU(),
            nn.Linear(hidden, n_terms),
        )

    def forward(self, hats: torch.Tensor) -> torch.Tensor:
        return F.softmax(self.net(hats), dim=-1)


class _AttnMixer(nn.Module):
    """Self-attention over term tokens -> softmax mix weights.

    Each term becomes a token ``hat_i * e_i`` with a learned type embedding, so
    the weight given to one term can depend on how large the others are.
    """

    def __init__(self, n_terms: int, dim: int = 32):
        super().__init__()
        if n_terms < 2:
            raise ValueError(f"attn mixer needs >= 2 terms, got {n_terms}")
        self.n_terms = int(n_terms)
        self.dim = int(dim)
        self.term_embed = nn.Parameter(torch.randn(n_terms, dim) * 0.02)
        self.w_q = nn.Linear(dim, dim, bias=False)
        self.w_k = nn.Linear(dim, dim, bias=False)
        self.w_v = nn.Linear(dim, dim, bias=False)
        self.out = nn.Linear(dim, 1)

    def forward(self, hats: torch.Tensor) -> torch.Tensor:
        tokens = hats.unsqueeze(-1) * self.term_embed.unsqueeze(0)  # (B, n, d)
        q = self.w_q(tokens)
        k = self.w_k(tokens)
        v = self.w_v(tokens)
        attn = torch.softmax(
            torch.matmul(q, k.transpose(-1, -2)) / (self.dim ** 0.5), dim=-1
        )
        logits = self.out(torch.matmul(attn, v)).squeeze(-1)  # (B, n)
        return F.softmax(logits, dim=-1)


class DeltaComposer(nn.Module):
    """Fold named geometry deltas into a single per-molecule margin delta."""

    def __init__(
        self,
        terms: Sequence[str] = DEFAULT_DELTA_TERMS,
        combine: str = "linear",
        weights: Optional[Sequence[float]] = None,
        ema_momentum: float = 0.99,
        gate_hidden: int = 32,
        attn_dim: int = 32,
        init_floor: float = 1e-3,
        temperature: float = 1.0,
        lse_normalization: str = "none",
    ):
        super().__init__()
        terms = tuple(terms)
        if not terms:
            raise ValueError("DeltaComposer needs at least one term.")
        for name in terms:
            if name not in VALID_DELTA_TERMS:
                raise ValueError(
                    f"Unknown delta term {name!r}. Valid: {VALID_DELTA_TERMS}"
                )
        combine = str(combine).lower()
        if combine not in VALID_COMBINE_MODES:
            raise ValueError(
                f"combine must be one of {VALID_COMBINE_MODES}, got {combine!r}"
            )
        if combine in ("gate", "attn") and len(terms) < 2:
            raise ValueError(f"combine={combine!r} needs >= 2 terms, got {terms}")

        self.terms = terms
        self.combine = combine
        self.ema_momentum = float(ema_momentum)
        self.init_floor = float(init_floor)
        self.temperature = float(temperature)
        if not math.isfinite(self.temperature) or self.temperature <= 0:
            raise ValueError("temperature must be finite and strictly positive")
        self.lse_normalization = str(lse_normalization).lower()
        if self.lse_normalization not in ("none", "ema"):
            raise ValueError("lse_normalization must be none or ema")
        if self.lse_normalization == "ema":
            if self.combine != "logsumexp":
                raise ValueError("lse_normalization=ema requires combine=logsumexp")
            if not math.isfinite(self.ema_momentum) or not 0 <= self.ema_momentum < 1:
                raise ValueError("EMA momentum must be finite and in [0, 1)")
            if not math.isfinite(self.init_floor) or self.init_floor <= 0:
                raise ValueError("EMA scale floor must be finite and positive")

        if weights is None:
            weights = [1.0] * len(terms)
        if len(weights) != len(terms):
            raise ValueError(
                f"weights must have length {len(terms)} to match {terms}"
            )
        self.register_buffer("weights", torch.tensor([float(w) for w in weights]))
        self.register_buffer("running_mean", torch.ones(len(terms)))
        self.register_buffer("initialized", torch.zeros(1, dtype=torch.bool))

        self.mixer: Optional[nn.Module] = None
        if combine == "gate":
            self.mixer = _GateMixer(len(terms), hidden=gate_hidden)
        elif combine == "attn":
            self.mixer = _AttnMixer(len(terms), dim=attn_dim)

        self.last_stats: Dict[str, float] = {}

    @property
    def needs_normalization(self) -> bool:
        return self.combine in ("norm", "gate", "attn") or (
            self.combine == "logsumexp" and self.lse_normalization == "ema"
        )

    @property
    def is_initialized(self) -> bool:
        return bool(self.initialized.item())

    def has_parameters(self) -> bool:
        return self.mixer is not None

    def _stack(self, values: Dict[str, torch.Tensor]) -> torch.Tensor:
        missing = [t for t in self.terms if t not in values]
        if missing:
            raise ValueError(f"missing delta terms {missing}; got {sorted(values)}")
        return torch.stack([values[t] for t in self.terms], dim=-1)  # (B, n)

    @torch.no_grad()
    def init_running_mean(self, values: Dict[str, torch.Tensor]) -> None:
        """Seed the per-term scale from observed data. Safe to call repeatedly."""
        if self.is_initialized:
            return
        v = self._stack(values).detach().float()
        mean = v.mean(dim=0).clamp(min=self.init_floor)
        self.running_mean.copy_(mean.to(self.running_mean.dtype))
        self.initialized.fill_(True)

    @torch.no_grad()
    def _update_running_mean(self, v: torch.Tensor) -> None:
        batch_mean = v.detach().float().mean(dim=0).clamp(min=self.init_floor)
        m = self.ema_momentum
        self.running_mean.mul_(m).add_((1.0 - m) * batch_mean.to(self.running_mean.dtype))

    def forward(
        self,
        values: Dict[str, torch.Tensor],
        update_stats: bool = True,
    ) -> torch.Tensor:
        v = self._stack(values)  # (B, n)
        if self.combine == "logsumexp":
            v = v.float()  # Normalize and aggregate half inputs in float32.
        if self.needs_normalization:
            if not self.is_initialized and (
                self.combine != "logsumexp" or (update_stats and self.training)
            ):
                self.init_running_mean(values)
            if update_stats and self.training:
                self._update_running_mean(v)
            mu = self.running_mean.to(v.dtype).clamp(min=self.init_floor)
            hats = v / mu
        else:
            hats = v

        w = self.weights.to(v.dtype)
        if self.combine == "logsumexp":
            # Optional EMA scaling precedes weighting and log-sum-exp. No
            # averaging, RMSE rescaling, or subtraction of T*log(K).
            weighted = hats.float() * self.weights.float()
            delta = self.temperature * torch.logsumexp(
                weighted / self.temperature, dim=-1
            )
            mix = self.weights.detach().expand_as(v)
        elif self.mixer is None:
            delta = (hats * w).sum(dim=-1)
            mix = w.detach().expand_as(hats)
        else:
            mix = self.mixer(hats.detach())  # (B, n)
            delta = (mix * hats).sum(dim=-1)

        if update_stats:
            stats: Dict[str, float] = {}
            with torch.no_grad():
                if self.combine == "logsumexp":
                    stats["delta_temperature"] = self.temperature
                    stats["delta_lse_normalized"] = float(self.lse_normalization == "ema")
                for i, name in enumerate(self.terms):
                    stats[f"delta_term_{name}"] = float(v[:, i].mean())
                    stats[f"delta_mu_{name}"] = float(self.running_mean[i])
                    stats[f"delta_w_{name}"] = float(mix[..., i].mean())
                    if self.combine == "logsumexp":
                        stats[f"delta_normalized_{name}"] = float(hats[:, i].mean())
                        stats[f"delta_contribution_{name}"] = float(
                            (weighted / self.temperature).softmax(dim=-1)[:, i].mean()
                        )
            self.last_stats = stats
        return delta


def build_delta_composer(cfg: dict) -> Optional[DeltaComposer]:
    """Build from a seal config. Returns None when the legacy RMSE delta is used."""
    combine = str(cfg.get("delta_combine", "off")).lower()
    if combine in ("off", "none", ""):
        return None
    terms = cfg.get("delta_terms", DEFAULT_DELTA_TERMS)
    if isinstance(terms, str):
        terms = [t.strip() for t in terms.split(",") if t.strip()]
    return DeltaComposer(
        terms=terms,
        combine=combine,
        weights=cfg.get("delta_weights"),
        ema_momentum=float(cfg.get("delta_ema_momentum", 0.99)),
        gate_hidden=int(cfg.get("delta_gate_hidden", 32)),
        attn_dim=int(cfg.get("delta_attn_dim", 32)),
        temperature=float(cfg.get("delta_temperature", 1.0)),
        lse_normalization=cfg.get("delta_lse_normalization", "none"),
    )
