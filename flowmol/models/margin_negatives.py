"""Gold-anchor negatives for the SEAL loss net.

Packed coordinates (N_atoms, 3). Topology stays on the graph; only positions move.
Negative Δ is molecule RMSE (no MMFF). Comparison is gold_anchor:

  hinge: relu(margin_ratio * α * RMSE(gt, neg) - E(neg) + E(gt))
  cali:  hinge + cali_beta * relu(E(neg) - E(gt) - margin_ratio * α * RMSE)
  regression: E(gt)^2 + (E(neg) - α * RMSE(gt, neg))^2

``seal.margin_negative_modes`` is a comma-separated list, e.g.
``interpolation:4,noise:2,topk:4,langevin:4``. Empty or ``none`` disables this.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple

import torch

from flowmol.models.loss_net import molecule_rmse

NEGATIVE_MODE_ALIASES = {
    "interp": "interpolation",
    "interpolation": "interpolation",
    "sphere": "interpolation_sphere",
    "interp_sphere": "interpolation_sphere",
    "interpolation_sphere": "interpolation_sphere",
    "noise": "noise",
    "gaussian": "noise",
    "topk": "topk",
    "top_k": "topk",
    "lang": "langevin",
    "langevin": "langevin",
}

@dataclass(frozen=True)
class MarginNegativeModeSpec:
    mode: str
    k: Optional[int] = None


@dataclass(frozen=True)
class MarginNegativeConfig:
    specs: Tuple[MarginNegativeModeSpec, ...]
    neg_margin_ratio: float = 1.0
    noise_std: float = 0.1
    topk_atoms: int = 2
    topk_std: float = 0.1
    default_k: int = 4
    langevin_eps: float = 0.1
    langevin_add_noise: bool = False
    langevin_filter: int = 0
    langevin_line_search: bool = True
    langevin_line_search_max_tries: int = 8
    langevin_line_search_shrink: float = 0.5

    @property
    def active(self) -> bool:
        return len(self.specs) > 0

    def resolved_k(self, spec: MarginNegativeModeSpec) -> int:
        return int(spec.k) if spec.k is not None else int(self.default_k)

    def summary(self) -> str:
        parts = [f"{spec.mode}×{self.resolved_k(spec)}" for spec in self.specs]
        return "[SEAL margin] negative modes: " + " + ".join(parts)

    @classmethod
    def from_seal_dict(cls, cfg: dict) -> "MarginNegativeConfig":
        modes = parse_margin_negative_modes(cfg.get("margin_negative_modes", ""))
        ratio = cfg.get("margin_neg_margin_ratio", cfg.get("margin_ratio", 1.0))
        return cls(
            specs=modes,
            neg_margin_ratio=float(ratio),
            noise_std=float(cfg.get("margin_noise_std", 0.1)),
            topk_atoms=int(cfg.get("margin_topk_atoms", 2)),
            topk_std=float(cfg.get("margin_topk_std", 0.1)),
            default_k=int(cfg.get("margin_negative_k", 4)),
            langevin_eps=float(cfg.get("margin_langevin_eps", 0.1)),
            langevin_add_noise=bool(cfg.get("margin_langevin_add_noise", False)),
            langevin_filter=int(cfg.get("margin_langevin_filter", 0)),
            langevin_line_search=bool(cfg.get("margin_langevin_line_search", True)),
            langevin_line_search_max_tries=int(
                cfg.get("margin_langevin_line_search_max_tries", 8)
            ),
            langevin_line_search_shrink=float(
                cfg.get("margin_langevin_line_search_shrink", 0.5)
            ),
        )


def parse_margin_negative_modes(modes_str: Optional[str]) -> Tuple[MarginNegativeModeSpec, ...]:
    text = str(modes_str or "").strip()
    if text.lower() in ("", "none"):
        return ()
    specs: List[MarginNegativeModeSpec] = []
    for part in text.split(","):
        part = part.strip()
        if not part:
            continue
        if ":" in part:
            mode_tok, k_tok = part.split(":", 1)
            k_val = int(k_tok.strip())
            if k_val < 1:
                raise ValueError(f"Negative count K must be >= 1 in {part!r}.")
            specs.append(MarginNegativeModeSpec(_resolve_mode(mode_tok), k_val))
        else:
            specs.append(MarginNegativeModeSpec(_resolve_mode(part)))
    if not specs:
        raise ValueError(f"margin_negative_modes parsed empty from {modes_str!r}.")
    return tuple(specs)


def _resolve_mode(token: str) -> str:
    key = token.strip().lower()
    if key not in NEGATIVE_MODE_ALIASES:
        raise ValueError(
            f"Unknown margin negative mode {token!r}. "
            f"Choose from {sorted(NEGATIVE_MODE_ALIASES)}."
        )
    return NEGATIVE_MODE_ALIASES[key]


def fake_atom_mask(atom_types: Optional[torch.Tensor], fake_atoms: bool) -> Optional[torch.Tensor]:
    """True on padding atoms. ``atom_types`` is one-hot (N, A)."""
    if not fake_atoms or atom_types is None:
        return None
    return atom_types.argmax(dim=-1) == (atom_types.shape[-1] - 1)


def sample_interp_negatives(
    x_hat: torch.Tensor,
    x_gt: torch.Tensor,
    node_batch_idx: torch.Tensor,
    batch_size: int,
    k: int,
) -> torch.Tensor:
    """(K, N, 3). Per-molecule α in [0, 1): α * pred + (1-α) * gold."""
    alpha = torch.rand(batch_size, k, device=x_hat.device, dtype=x_hat.dtype)
    alpha_n = alpha[node_batch_idx].transpose(0, 1).unsqueeze(-1)
    return alpha_n * x_hat.unsqueeze(0) + (1.0 - alpha_n) * x_gt.unsqueeze(0)


def sample_interp_sphere_negatives(
    x_hat: torch.Tensor,
    x_gt: torch.Tensor,
    k: int,
) -> torch.Tensor:
    """(K, N, 3). Per-atom uniform sample in the ball with (pred, gold) as diameter."""
    center = ((x_hat + x_gt) * 0.5).unsqueeze(0)
    radius = (torch.linalg.norm(x_hat - x_gt, dim=-1, keepdim=True) + 1e-8) * 0.5
    direction = torch.randn(k, x_hat.shape[0], 3, device=x_hat.device, dtype=x_hat.dtype)
    direction = direction / torch.linalg.norm(direction, dim=-1, keepdim=True).clamp(min=1e-8)
    u = torch.rand(k, x_hat.shape[0], 1, device=x_hat.device, dtype=x_hat.dtype)
    return center + (u ** (1.0 / 3.0)) * radius.unsqueeze(0) * direction


def _topk_atom_mask(
    x_hat: torch.Tensor,
    x_gt: torch.Tensor,
    node_batch_idx: torch.Tensor,
    batch_num_nodes: torch.Tensor,
    k_atoms: int,
    fake_mask: Optional[torch.Tensor],
) -> torch.Tensor:
    err = torch.linalg.norm(x_hat - x_gt, dim=-1)
    if fake_mask is not None:
        err = err.masked_fill(fake_mask, -1.0)
    chosen = torch.zeros(x_hat.shape[0], dtype=torch.bool, device=x_hat.device)
    offset = 0
    for i in range(int(batch_num_nodes.shape[0])):
        n_i = int(batch_num_nodes[i].item())
        if n_i <= 0:
            continue
        e = err[offset:offset + n_i]
        valid = e >= 0
        kk = min(int(k_atoms), int(valid.sum().item()))
        if kk > 0:
            local = torch.topk(e, kk).indices
            chosen[offset + local] = True
        offset += n_i
    if fake_mask is not None:
        chosen = chosen & ~fake_mask
    return chosen


def sample_noise_negatives(
    x_hat: torch.Tensor,
    k: int,
    std: float,
    atom_mask: Optional[torch.Tensor],
) -> torch.Tensor:
    """Cumulative Gaussian noise. ``atom_mask`` selects atoms that move. Returns (K, N, 3)."""
    if std <= 0.0:
        raise ValueError("noise std must be > 0.")
    y = x_hat.detach().clone()
    traj: List[torch.Tensor] = []
    for _ in range(k):
        noise = torch.randn_like(y)
        if atom_mask is not None:
            noise = noise * atom_mask.to(noise.dtype).unsqueeze(-1)
        y = y + float(std) * noise
        traj.append(y.clone())
    return torch.stack(traj, dim=0)


def _langevin_segment_last_indices(k_steps: int, n_segments: int) -> List[int]:
    if n_segments < 1:
        raise ValueError("segment count n must be >= 1")
    if n_segments > k_steps:
        raise ValueError(f"segment count n={n_segments} must be <= trajectory length {k_steps}")
    base = k_steps // n_segments
    rem = k_steps % n_segments
    sizes = [base + (1 if i >= n_segments - rem else 0) for i in range(n_segments)]
    out: List[int] = []
    cursor = 0
    for size in sizes:
        cursor += size
        out.append(cursor - 1)
    return out


def sample_langevin_negatives(
    x_hat: torch.Tensor,
    x_gt: torch.Tensor,
    node_batch_idx: torch.Tensor,
    batch_num_nodes: torch.Tensor,
    energy_fn: Callable[[torch.Tensor], torch.Tensor],
    steps: int,
    eps: float,
    fake_mask: Optional[torch.Tensor],
    add_noise: bool,
    line_search: bool,
    line_search_max_tries: int,
    line_search_shrink: float,
    traj_segment_filter: int,
) -> torch.Tensor:
    """Gradient steps on E(x). Line search keeps a step only when RMSE to gold drops.

    Returns (K, N, 3). K can be smaller than ``steps`` when line search rejects a step
    or ``traj_segment_filter`` keeps a subset.
    """
    if eps <= 0.0:
        raise ValueError("margin_langevin_eps must be > 0.")
    if line_search and not (0.0 < line_search_shrink < 1.0):
        raise ValueError("margin_langevin_line_search_shrink must be in (0, 1).")

    batch_size = int(batch_num_nodes.shape[0])
    x = x_hat.detach().clone()
    trajectory: List[torch.Tensor] = []

    for _ in range(max(1, int(steps))):
        x_leaf = x.detach().requires_grad_(True)
        with torch.enable_grad():
            energy = energy_fn(x_leaf)
            if energy.ndim != 1 or energy.shape[0] != batch_size:
                raise ValueError(
                    f"Langevin expects per-molecule energy (B,), got {tuple(energy.shape)}"
                )
            grad = torch.autograd.grad(energy.mean(), x_leaf, create_graph=False)[0]
        grad_d = grad.detach()
        if fake_mask is not None:
            grad_d = grad_d.clone()
            grad_d[fake_mask] = 0
        x_base = x_leaf.detach()

        if line_search:
            with torch.no_grad():
                m0 = molecule_rmse(x_base, x_gt, node_batch_idx, batch_num_nodes)
                step = x_base.new_full((batch_size,), float(eps))
                accepted = torch.zeros(batch_size, dtype=torch.bool, device=x_base.device)
                x_out = x_base.clone()
                for _try in range(max(1, int(line_search_max_tries))):
                    step_n = step[node_batch_idx].unsqueeze(-1)
                    x_try = x_base - step_n * grad_d
                    ok = molecule_rmse(x_try, x_gt, node_batch_idx, batch_num_nodes) < m0
                    newly = ok & ~accepted
                    if bool(newly.any().item()):
                        node_new = newly[node_batch_idx]
                        x_out = x_out.clone()
                        x_out[node_new] = x_try[node_new]
                        if add_noise:
                            noise = torch.randn_like(x_base)
                            if fake_mask is not None:
                                noise = noise.clone()
                                noise[fake_mask] = 0
                            x_out[node_new] = x_out[node_new] + step_n[node_new] * noise[node_new]
                        accepted = accepted | newly
                    if bool(accepted.all().item()):
                        break
                    step = torch.where(accepted, step, step * float(line_search_shrink))
                x = x_out
                if bool(accepted.any().item()):
                    trajectory.append(x.clone())
        else:
            step_n = x_base.new_full((x_base.shape[0], 1), float(eps))
            if add_noise:
                noise = torch.randn_like(x_base)
                if fake_mask is not None:
                    noise = noise.clone()
                    noise[fake_mask] = 0
                x = x_base - step_n * grad_d + step_n * noise
            else:
                x = x_base - step_n * grad_d
            trajectory.append(x.clone())

    if not trajectory:
        return x_hat.new_zeros(0, x_hat.shape[0], 3)
    neg = torch.stack(trajectory, dim=0)
    if traj_segment_filter > 0 and neg.shape[0] > 0:
        n_keep = min(int(traj_segment_filter), int(neg.shape[0]))
        idx = _langevin_segment_last_indices(int(neg.shape[0]), n_keep)
        neg = neg[idx]
    return neg


def sample_margin_negatives(
    cfg: MarginNegativeConfig,
    x_hat: torch.Tensor,
    x_gt: torch.Tensor,
    node_batch_idx: torch.Tensor,
    batch_num_nodes: torch.Tensor,
    fake_mask: Optional[torch.Tensor],
    energy_fn: Callable[[torch.Tensor], torch.Tensor],
) -> Tuple[torch.Tensor, Tuple[str, ...]]:
    """Concatenate configured samplers. Positions are detached. Returns (K, N, 3), mode ids."""
    x_hat = x_hat.detach()
    x_gt = x_gt.detach()
    batch_size = int(batch_num_nodes.shape[0])
    real = None if fake_mask is None else ~fake_mask
    chunks: List[torch.Tensor] = []
    mode_ids: List[str] = []

    for spec in cfg.specs:
        k = cfg.resolved_k(spec)
        if spec.mode == "interpolation":
            chunk = sample_interp_negatives(x_hat, x_gt, node_batch_idx, batch_size, k)
        elif spec.mode == "interpolation_sphere":
            chunk = sample_interp_sphere_negatives(x_hat, x_gt, k)
        elif spec.mode == "noise":
            chunk = sample_noise_negatives(x_hat, k, cfg.noise_std, real)
        elif spec.mode == "topk":
            atom_mask = _topk_atom_mask(
                x_hat, x_gt, node_batch_idx, batch_num_nodes, cfg.topk_atoms, fake_mask
            )
            chunk = sample_noise_negatives(x_hat, k, cfg.topk_std, atom_mask)
        elif spec.mode == "langevin":
            chunk = sample_langevin_negatives(
                x_hat,
                x_gt,
                node_batch_idx,
                batch_num_nodes,
                energy_fn,
                steps=k,
                eps=cfg.langevin_eps,
                fake_mask=fake_mask,
                add_noise=cfg.langevin_add_noise,
                line_search=cfg.langevin_line_search,
                line_search_max_tries=cfg.langevin_line_search_max_tries,
                line_search_shrink=cfg.langevin_line_search_shrink,
                traj_segment_filter=cfg.langevin_filter,
            )
        else:
            raise ValueError(f"Unhandled margin negative mode={spec.mode!r}")
        if chunk.shape[0] == 0:
            continue
        chunks.append(chunk.detach())
        mode_ids.extend([spec.mode] * int(chunk.shape[0]))

    if not chunks:
        return x_hat.new_zeros(0, x_hat.shape[0], 3), ()
    return torch.cat(chunks, dim=0), tuple(mode_ids)


def rmse_per_negative(
    neg: torch.Tensor,
    x_gt: torch.Tensor,
    node_batch_idx: torch.Tensor,
    batch_num_nodes: torch.Tensor,
    node_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """(K, N, 3) -> RMSE (B, K) against gold coordinates."""
    return torch.stack(
        [
            molecule_rmse(
                neg[i], x_gt, node_batch_idx, batch_num_nodes, node_mask=node_mask
            )
            for i in range(neg.shape[0])
        ],
        dim=1,
    )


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
