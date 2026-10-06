"""Coordinate RMSE against gold, the default SEAL margin Δ."""

from __future__ import annotations

from typing import Optional

import torch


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
