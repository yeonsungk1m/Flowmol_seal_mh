"""Shared early-fusion inputs for every loss-net backbone.

A loss-net scores how compatible a candidate (clean) molecule is with the noisy
state and time the task-net saw. Every backbone gets the same node and edge
features from ``EarlyFusionFeatures``; backbones differ only in how they mix
them. The layout follows seal-mol's EarlyFusionLossNet, condition first:

  node = [x_t, emb(a_t), emb(c_t), time(t), x, emb(a), emb(c)]
  edge = [emb(e_t), rbf(|x_t,i - x_t,j|), emb(e), rbf(|x_i - x_j|)]

With ``condition_on_input=False`` only the candidate half is used.

Categoricals are one-hot (gold, noisy state) or softmax (prediction) and are
embedded as ``p @ W``. Each table has one extra row for the CTMC mask class,
which only the noisy state uses.

Features are packed like the DGL graph: nodes (N, F) and all directed edges
(E, F). FlowMol orders each molecule's edges as the upper triangle followed by
the lower triangle in the same order, so per-edge values predicted on upper
edges are mirrored with ``symmetrize_edges``.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Dict, Optional, Tuple

import dgl
import torch
from torch import nn

from flowmol.utils.embedding import get_time_embedding

CATEGORICAL = ("a", "c", "e")


@dataclass
class LossNetInput:
    """What the loss-net scores. Tensors are packed over the batched graph ``g``."""

    g: dgl.DGLGraph
    candidate: Dict[str, torch.Tensor]            # x (N,3), a (N,A), c (N,C), e (E,B)
    condition: Optional[Dict[str, torch.Tensor]]  # same keys plus t (B,)
    real: torch.Tensor                            # (N,) bool, False on fake atoms

    def with_positions(self, x: torch.Tensor) -> "LossNetInput":
        """Same candidate and condition with coordinates replaced (negatives, Langevin)."""
        return replace(self, candidate={**self.candidate, "x": x})


@dataclass
class FeatureBatch:
    """Encoded loss-net input handed to a backbone."""

    g: dgl.DGLGraph
    node: torch.Tensor            # (N, node_dim)
    edge: torch.Tensor            # (E, edge_dim), all directed edges
    positions: torch.Tensor       # (N, 3) candidate coordinates
    real: torch.Tensor            # (N,) bool
    node_batch_idx: torch.Tensor  # (N,)


def fake_atom_mask(atom_types: Optional[torch.Tensor], fake_atoms: bool) -> Optional[torch.Tensor]:
    """True on padding atoms. ``atom_types`` is one-hot (N, A)."""
    if not fake_atoms or atom_types is None:
        return None
    return atom_types.argmax(dim=-1) == (atom_types.shape[-1] - 1)


def real_atom_mask(g: dgl.DGLGraph, fake_atoms: bool) -> torch.Tensor:
    """(N,) True on real atoms, from GT atom types."""
    pad = fake_atom_mask(g.ndata["a_1_true"], fake_atoms)
    if pad is None:
        return torch.ones(g.num_nodes(), dtype=torch.bool, device=g.device)
    return ~pad


def symmetrize_edges(e_upper: torch.Tensor, upper_edge_mask: torch.Tensor) -> torch.Tensor:
    """Mirror per-upper-edge values onto every directed edge."""
    e = e_upper.new_zeros(upper_edge_mask.shape[0], e_upper.shape[-1])
    e[upper_edge_mask] = e_upper
    e[~upper_edge_mask] = e_upper
    return e


def noisy_state(g: dgl.DGLGraph, t: torch.Tensor) -> Dict[str, torch.Tensor]:
    """Snapshot the noisy input the vector field sees. Call before it runs."""
    state = {k: g.ndata[f"{k}_t"].detach().float() for k in ("x", "a", "c")}
    state["e"] = g.edata["e_t"].detach().float()
    state["t"] = t.detach().clone()
    return state


def gold_candidate(g: dgl.DGLGraph) -> Dict[str, torch.Tensor]:
    cand = {k: g.ndata[f"{k}_1_true"].float() for k in ("x", "a", "c")}
    cand["e"] = g.edata["e_1_true"].float()
    return cand


def predicted_candidate(
    g: dgl.DGLGraph,
    vf_output: Dict[str, torch.Tensor],
    upper_edge_mask: torch.Tensor,
    categories: str = "pred",
) -> Dict[str, torch.Tensor]:
    """Endpoint prediction as a candidate. Gradients flow back to the task-net.

    ``categories='gold'`` keeps GT atom/charge/bond one-hots, so the candidate
    differs from gold only in coordinates.
    """
    if categories == "gold":
        cand = gold_candidate(g)
        cand["x"] = vf_output["x"]
        return cand
    if categories != "pred":
        raise ValueError(f"candidate_categories must be pred or gold, got {categories!r}")
    return {
        "x": vf_output["x"],
        "a": vf_output["a"].softmax(-1),
        "c": vf_output["c"].softmax(-1),
        "e": symmetrize_edges(vf_output["e"].softmax(-1), upper_edge_mask),
    }


def distance_rbf(distance: torch.Tensor, centers: int, cutoff: float) -> torch.Tensor:
    """(...,) distances -> (..., centers) Gaussian RBF on [0, cutoff]."""
    mu = torch.linspace(0.0, cutoff, centers, device=distance.device, dtype=distance.dtype)
    width = cutoff / (centers - 1)
    return torch.exp(-((distance[..., None] - mu) / width).square())


def edge_distance(g: dgl.DGLGraph, x: torch.Tensor) -> torch.Tensor:
    """(E,) distance per directed edge; epsilon keeps gradients finite at zero."""
    src, dst = g.edges()
    return ((x[src] - x[dst]).square().sum(-1) + 1e-8).sqrt()


def masked_mean_pool(
    h: torch.Tensor, real: torch.Tensor, node_batch_idx: torch.Tensor, batch_size: int
) -> torch.Tensor:
    """(N, D) -> (B, D) mean over real atoms."""
    w = real.to(h.dtype).unsqueeze(-1)
    total = h.new_zeros(batch_size, h.shape[-1]).index_add_(0, node_batch_idx, h * w)
    count = h.new_zeros(batch_size, 1).index_add_(0, node_batch_idx, w)
    return total / count.clamp(min=1)


def dense_index(g: dgl.DGLGraph) -> Tuple[int, torch.Tensor, torch.Tensor]:
    """Max atoms per molecule, batch id and local index of every node."""
    sizes = g.batch_num_nodes()
    n = int(sizes.max())
    batch = torch.repeat_interleave(torch.arange(len(sizes), device=g.device), sizes)
    local = torch.arange(g.num_nodes(), device=g.device) - (sizes.cumsum(0) - sizes)[batch]
    return n, batch, local


def dense_nodes(g: dgl.DGLGraph, values: torch.Tensor) -> torch.Tensor:
    """(N, F) -> (B, n, F), zeros on padding. Keeps gradients."""
    n, batch, local = dense_index(g)
    out = values.new_zeros(g.batch_size, n, values.shape[-1])
    out[batch, local] = values
    return out


def dense_edges(g: dgl.DGLGraph, values: torch.Tensor) -> torch.Tensor:
    """(E, F) over directed edges -> (B, n, n, F), zeros on the diagonal and padding."""
    n, batch, local = dense_index(g)
    src, dst = g.edges()
    out = values.new_zeros(g.batch_size, n, n, values.shape[-1])
    out[batch[src], local[src], local[dst]] = values
    return out


class EarlyFusionFeatures(nn.Module):
    def __init__(
        self,
        n_cat: Dict[str, int],
        condition_on_input: bool = True,
        embed_dim: int = 64,
        time_dim: int = 64,
        rbf_centers: int = 32,
        rbf_cutoff: float = 6.0,
    ):
        super().__init__()
        self.condition_on_input = bool(condition_on_input)
        self.time_dim = int(time_dim)
        self.rbf_centers = int(rbf_centers)
        self.rbf_cutoff = float(rbf_cutoff)
        # Last row is the noisy CTMC mask; clean candidates have no mask class.
        self.embeddings = nn.ModuleDict(
            {k: nn.Embedding(int(n_cat[k]) + 1, embed_dim) for k in CATEGORICAL}
        )
        node = 3 + 2 * embed_dim
        edge = embed_dim + self.rbf_centers
        self.node_dim = node + (node + self.time_dim if self.condition_on_input else 0)
        self.edge_dim = edge * (2 if self.condition_on_input else 1)

    def embed(self, key: str, probabilities: torch.Tensor) -> torch.Tensor:
        weight = self.embeddings[key].weight
        return probabilities.to(weight.dtype) @ weight[: probabilities.size(-1)]

    def _state(self, g: dgl.DGLGraph, state: Dict[str, torch.Tensor]):
        node = [state["x"], self.embed("a", state["a"]), self.embed("c", state["c"])]
        rbf = distance_rbf(edge_distance(g, state["x"]), self.rbf_centers, self.rbf_cutoff)
        edge = [self.embed("e", state["e"]), rbf]
        return node, edge

    def forward(self, inp: LossNetInput) -> FeatureBatch:
        g = inp.g
        x = inp.candidate["x"]
        node, edge = self._state(g, inp.candidate)
        node_batch_idx = torch.repeat_interleave(
            torch.arange(g.batch_size, device=g.device), g.batch_num_nodes()
        )
        if self.condition_on_input:
            if inp.condition is None:
                raise ValueError("condition_on_input=True requires the noisy state and time")
            cond = {k: v.to(x.dtype) for k, v in inp.condition.items()}
            cond_node, cond_edge = self._state(g, cond)
            time = get_time_embedding(cond["t"], self.time_dim).to(x.dtype)[node_batch_idx]
            node = cond_node + [time] + node
            edge = cond_edge + edge
        return FeatureBatch(
            g=g,
            node=torch.cat(node, dim=-1),
            edge=torch.cat(edge, dim=-1),
            positions=x,
            real=inp.real,
            node_batch_idx=node_batch_idx,
        )
