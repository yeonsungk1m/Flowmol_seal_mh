"""Multi-head margin Δ: one geometry violation per energy head.

Heads are named after geometry terms (``rmse`` / ``bond`` / ``angle`` /
``dihedral`` / ``clash``) and are never mixed into one number; each head of the
loss-net is ranked against its own column.
"""

from __future__ import annotations

from typing import Optional, Sequence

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
