"""Graph-conditioned coordinate sampling for an unconditional FlowMol3 checkpoint.

FlowMol3 is trained as a joint model of coordinates X and discrete graph
features (atom type A, formal charge C, bond type E). The checkpoint does not
contain a conditional likelihood p(X | G). This module does not retrain it.

What it does
------------
``conditional_path`` (default): at integrator time t, set A, C, and E to a
draw from the CTMC forward kernel conditioned on the gold graph. That is the
same marginal used by ``CTMCVectorField.sample_conditional_path``: each token
is the gold class with probability alpha_t and the mask token otherwise.
Only the coordinate Euler update is kept. Categorical updates proposed by the
model are discarded. The saved graph is the input graph.

``hard_clamp``: write the clean gold graph into A, C, and E at every time,
including times where training only showed mask tokens. This is a coarser,
off-distribution approximation and is not the default.

Neither procedure is exact conditional generation. There is no importance
weight, and the coordinate field was trained on the joint noisy state rather
than on a graph-conditional objective. A correct conditional model would need
retraining with G held as an observed condition, or a new posterior sampler.
"""

from __future__ import annotations

import hashlib
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence

import dgl
import torch
import torch.nn.functional as F

from flowmol.data_processing.utils import build_edge_idxs, get_batch_idxs, get_upper_edge_mask
from flowmol.models.flowmol import FlowMol


CONDITIONING_STATUS = "approximate"
CONDITIONING_NOTE = (
    "Approximate only. FlowMol3 checkpoints are joint unconditional CTMC models. "
    "Coordinates are integrated while the graph follows the training-time CTMC "
    "conditional path p(A_t, C_t, E_t | G). This is not exact p(X | G)."
)


@dataclass
class GraphCondition:
    """Molecular graph with no 3D coordinates."""

    molecule_id: int
    atom_index: torch.Tensor
    charge: torch.Tensor
    bond_idxs: torch.Tensor
    bond_types: torch.Tensor
    symbols: List[str]
    upper_bond_index: torch.Tensor

    @property
    def n_atoms(self) -> int:
        return int(self.atom_index.shape[0])


@dataclass
class NoiseDraw:
    """Initial coordinates and the uniform draws that reveal the graph."""

    x0: torch.Tensor
    atom_u: torch.Tensor
    charge_u: torch.Tensor
    bond_u: torch.Tensor


def conformer_seed(base_seed: int, molecule_id: int, conformer_id: int) -> int:
    mixed = (
        int(base_seed) * 1_000_003
        + (int(molecule_id) + 1) * 9_176
        + (int(conformer_id) + 1) * 131
        + 17
    )
    return int(mixed % (2**63 - 1))


def reveal_tokens(
    gold_index: torch.Tensor,
    uniform: torch.Tensor,
    alpha: float,
    mask_index: int,
    n_classes: int,
    mode: str,
) -> torch.Tensor:
    """One-hot CTMC state at a single time, mask channel included.

    Matches ``CTMCVectorField.sample_conditional_path``: a site is masked when
    ``uniform < 1 - alpha``. ``hard_clamp`` ignores ``uniform`` and keeps gold.
    """
    tokens = gold_index.long().clone()
    if mode == "hard_clamp":
        pass
    elif mode == "conditional_path":
        tokens[uniform < (1.0 - float(alpha))] = int(mask_index)
    else:
        raise ValueError(f"conditioning_mode must be conditional_path or hard_clamp, got {mode!r}")
    if int(tokens.min()) < 0 or int(tokens.max()) >= n_classes:
        raise RuntimeError("Revealed token index is outside the CTMC vocabulary")
    return F.one_hot(tokens, num_classes=n_classes).float()


def upper_bond_labels(n_atoms: int, bond_idxs: torch.Tensor, bond_types: torch.Tensor) -> torch.Tensor:
    """Bond-type index for each upper-triangle pair, in ``build_edge_idxs`` order."""
    adjacency = torch.zeros(n_atoms, n_atoms, dtype=torch.long)
    if bond_idxs.numel():
        index = bond_idxs.long()
        order = bond_types.long()
        adjacency[index[:, 0], index[:, 1]] = order
        adjacency[index[:, 1], index[:, 0]] = order
    edges = build_edge_idxs(n_atoms)
    n_upper = n_atoms * (n_atoms - 1) // 2
    return adjacency[edges[0, :n_upper], edges[1, :n_upper]]


def build_shared_noise(
    graphs: Sequence[GraphCondition],
    n_conformers: Sequence[int],
    n_timesteps: int,
    base_seed: int,
) -> List[List[NoiseDraw]]:
    """Coordinate prior and reveal uniforms. Independent of model weights and of gold coordinates.

    The coordinate prior matches ``centered_normal_prior_batched_graph``: standard
    normal coordinates with the center of mass removed. That function accepts a
    ``std`` argument and does not use it, so the checkpoint prior std is not applied.
    """
    if n_timesteps < 2:
        raise ValueError("n_timesteps must be at least 2")
    if len(graphs) != len(n_conformers):
        raise ValueError("Each conditioned graph needs its own conformer count")
    draws = []
    for graph, count in zip(graphs, n_conformers):
        per_conformer = []
        n_upper = graph.n_atoms * (graph.n_atoms - 1) // 2
        for conformer_id in range(int(count)):
            generator = torch.Generator(device="cpu")
            generator.manual_seed(conformer_seed(base_seed, graph.molecule_id, conformer_id))
            x0 = torch.randn(graph.n_atoms, 3, generator=generator)
            x0 = x0 - x0.mean(dim=0, keepdim=True)
            per_conformer.append(
                NoiseDraw(
                    x0=x0,
                    atom_u=torch.rand(n_timesteps, graph.n_atoms, generator=generator),
                    charge_u=torch.rand(n_timesteps, graph.n_atoms, generator=generator),
                    bond_u=torch.rand(n_timesteps, n_upper, generator=generator),
                )
            )
        draws.append(per_conformer)
    return draws


def noise_fingerprint(draws: Sequence[Sequence[NoiseDraw]]) -> str:
    digest = hashlib.sha1()
    for molecule in draws:
        for draw in molecule:
            digest.update(draw.x0.numpy().tobytes())
            digest.update(draw.atom_u.numpy().tobytes())
    return digest.hexdigest()


def load_checkpoint(path: Path, device: torch.device):
    """Restore FlowMol from the checkpoint's own hyperparameters."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(
            f"Checkpoint not found: {path}\n"
            "Edit BASELINE_CKPT and SEAL_CKPT in evaluation/conditional_conformer/run_eval.sh."
        )
    try:
        payload = torch.load(path, map_location="cpu", weights_only=False)
    except Exception as exc:
        raise RuntimeError(f"Could not read checkpoint {path}: {exc}") from exc
    hyperparameters = payload.get("hyper_parameters")
    if not isinstance(hyperparameters, dict) or not hyperparameters:
        raise RuntimeError(
            f"{path} has no Lightning hyper_parameters. "
            "This evaluation restores each model from its checkpoint and will not substitute another config."
        )
    required = (
        "atom_type_map",
        "parameterization",
        "prior_config",
        "marginal_dists_file",
        "n_atoms_hist_file",
        "vector_field_config",
    )
    missing = [key for key in required if key not in hyperparameters]
    if missing:
        raise RuntimeError(
            f"{path} is missing hyperparameters {missing}. "
            "Refusing to guess a model configuration."
        )
    if str(hyperparameters.get("parameterization")) != "ctmc":
        raise RuntimeError(
            f"{path} uses parameterization={hyperparameters.get('parameterization')!r}. "
            "Coordinate-only integration is implemented for CTMC checkpoints only. "
            "No conformers were written."
        )
    for key in ("marginal_dists_file", "n_atoms_hist_file"):
        recorded = Path(hyperparameters[key])
        if not recorded.is_file():
            raise RuntimeError(
                f"{path} records {key}={hyperparameters[key]!r}, which is not a file from the "
                "repository root. Start the evaluation from the repository root. "
                "The checkpoint itself was not modified."
            )
    del payload
    try:
        model = FlowMol.load_from_checkpoint(str(path), map_location=device)
    except Exception as exc:
        raise RuntimeError(
            f"Failed to restore FlowMol from {path}. "
            f"The saved hyperparameters are incompatible with the current FlowMol class: {exc}"
        ) from exc
    model.eval()
    model.to(device)
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model, hyperparameters


def task_signature(hyperparameters: dict) -> dict:
    """Fields that must agree for the two checkpoints to encode the same graph."""
    return {
        "atom_type_map": list(hyperparameters.get("atom_type_map") or []),
        "explicit_aromaticity": bool(hyperparameters.get("explicit_aromaticity", False)),
        "exclude_charges": bool(hyperparameters.get("exclude_charges", False)),
        "parameterization": hyperparameters.get("parameterization"),
        "n_atom_charges": hyperparameters.get("n_atom_charges", 6),
    }


def architecture_signature(hyperparameters: dict) -> dict:
    return {
        "fake_atom_p": hyperparameters.get("fake_atom_p", 0.0),
        "interpolant_scheduler_config": hyperparameters.get("interpolant_scheduler_config"),
        "prior_config": hyperparameters.get("prior_config"),
        "vector_field_config": hyperparameters.get("vector_field_config"),
        "seal_type": (hyperparameters.get("seal_config") or {}).get("type", "baseline"),
    }


def assert_compatible(reference: dict, other: dict, other_name: str) -> None:
    left = task_signature(reference)
    right = task_signature(other)
    if left != right:
        raise RuntimeError(
            "The two checkpoints do not encode atom types, charges, or bonds the same way, "
            f"so they cannot be compared on one conditioned graph.\n"
            f"baseline/reference: {left}\n{other_name}: {right}"
        )


class _Batch:
    def __init__(self, items, model, mode: str):
        self.items = items
        self.model = model
        self.mode = mode
        field = model.vector_field
        self.mask_index = field.mask_idxs
        self.n_classes = {feat: field.n_cat_feats[feat] + 1 for feat in ("a", "c", "e")}
        graphs = []
        for item in items:
            edges = build_edge_idxs(item["graph"].n_atoms)
            graphs.append(dgl.graph((edges[0], edges[1]), num_nodes=item["graph"].n_atoms))
        self.graph = dgl.batch(graphs)

    def install(self, time_index: int, alpha_row: torch.Tensor, order: Sequence[str]) -> None:
        alpha = {feat: float(alpha_row[order.index(feat)]) for feat in ("a", "c", "e")}
        atoms, charges, bonds = [], [], []
        for item in self.items:
            graph = item["graph"]
            noise = item["noise"]
            atoms.append(
                reveal_tokens(
                    graph.atom_index,
                    noise.atom_u[time_index],
                    alpha["a"],
                    self.mask_index["a"],
                    self.n_classes["a"],
                    self.mode,
                )
            )
            charges.append(
                reveal_tokens(
                    graph.charge.long() + 2,
                    noise.charge_u[time_index],
                    alpha["c"],
                    self.mask_index["c"],
                    self.n_classes["c"],
                    self.mode,
                )
            )
            revealed = reveal_tokens(
                graph.upper_bond_index,
                noise.bond_u[time_index],
                alpha["e"],
                self.mask_index["e"],
                self.n_classes["e"],
                self.mode,
            )
            bonds.append(torch.cat([revealed, revealed], dim=0))
        device = self.graph.device
        self.graph.ndata["a_t"] = torch.cat(atoms, dim=0).to(device)
        self.graph.ndata["c_t"] = torch.cat(charges, dim=0).to(device)
        self.graph.edata["e_t"] = torch.cat(bonds, dim=0).to(device)

    def assert_final_graph(self) -> None:
        atoms = torch.cat([item["graph"].atom_index for item in self.items]).to(self.graph.device)
        charges = torch.cat([item["graph"].charge.long() + 2 for item in self.items]).to(self.graph.device)
        bonds = []
        for item in self.items:
            label = item["graph"].upper_bond_index
            bonds.append(torch.cat([label, label], dim=0))
        bonds = torch.cat(bonds).to(self.graph.device)
        if not torch.equal(self.graph.ndata["a_t"].argmax(-1), atoms):
            raise RuntimeError("Final atom types do not match the conditioned graph")
        if not torch.equal(self.graph.ndata["c_t"].argmax(-1), charges):
            raise RuntimeError("Final charges do not match the conditioned graph")
        if not torch.equal(self.graph.edata["e_t"].argmax(-1), bonds):
            raise RuntimeError("Final bond types do not match the conditioned graph")


@torch.no_grad()
def sample_conformers(
    model: FlowMol,
    graphs: Sequence[GraphCondition],
    noises: Sequence[Sequence[NoiseDraw]],
    n_timesteps: int,
    conditioning_mode: str,
    batch_size: int,
    device: torch.device,
) -> List[dict]:
    """Integrate coordinates. Gold 3D coordinates are not an argument of this function."""
    if model.parameterization != "ctmc":
        raise RuntimeError(
            f"Refusing to sample parameterization={model.parameterization!r}. "
            "Only CTMC checkpoints are supported, and no conformers were written."
        )
    if len(graphs) != len(noises):
        raise ValueError("Noise bank does not align with the conditioned graphs")
    field = model.vector_field
    order = list(field.canonical_feat_order)
    for feat in ("x", "a", "c", "e"):
        if feat not in order:
            raise RuntimeError(f"Checkpoint feature order {order} has no {feat}")

    work = []
    for graph, molecule_noise in zip(graphs, noises):
        if len(molecule_noise) == 0:
            raise ValueError(f"Molecule {graph.molecule_id} has no noise draws")
        for conformer_id, noise in enumerate(molecule_noise):
            if noise.x0.shape[0] != graph.n_atoms:
                raise ValueError("Initial coordinates do not match the graph")
            work.append({"graph": graph, "noise": noise, "conformer_id": conformer_id})

    time = torch.linspace(0, 1, n_timesteps, device=device)
    alpha = field.interpolant_scheduler.alpha_t(time)
    alpha_prime = field.interpolant_scheduler.alpha_t_prime(time)
    flat = []
    n_batches = (len(work) + batch_size - 1) // batch_size
    logger = logging.getLogger("conditional_conformer")
    for start in range(0, len(work), batch_size):
        batch_index = start // batch_size
        if batch_index % 25 == 0:
            logger.info("Integrating batch %d/%d (%d conformers)", batch_index + 1, n_batches, len(work))
        items = work[start : start + batch_size]
        batch = _Batch(items, model, conditioning_mode)
        batch.graph = batch.graph.to(device)
        node_batch_idx, edge_batch_idx = get_batch_idxs(batch.graph)
        upper_edge_mask = get_upper_edge_mask(batch.graph)
        batch.graph.ndata["x_t"] = torch.cat([item["noise"].x0 for item in items], dim=0).to(device)
        batch.install(0, alpha[0], order)
        destination = None
        for step_index in range(1, n_timesteps):
            batch.graph, destination = field.step(
                batch.graph,
                time[step_index],
                time[step_index - 1],
                alpha[step_index - 1],
                alpha[step_index],
                alpha_prime[step_index - 1],
                node_batch_idx,
                edge_batch_idx,
                upper_edge_mask,
                cat_temp_func=field.cat_temp_func,
                forward_weight_func=field.forward_weight_func,
                prev_dst_dict=destination,
                dfm_type=None,
                stochasticity=None,
                high_confidence_threshold=None,
                last_step=step_index == n_timesteps - 1,
            )
            batch.install(step_index, alpha[step_index], order)
        batch.assert_final_graph()
        pieces = torch.split(batch.graph.ndata["x_t"].detach().cpu(), [item["graph"].n_atoms for item in items])
        for item, positions in zip(items, pieces):
            centered = positions - positions.mean(dim=0, keepdim=True)
            if not torch.isfinite(centered).all():
                raise RuntimeError(f"Non-finite coordinates for molecule {item['graph'].molecule_id}")
            flat.append(
                {
                    "molecule_id": item["graph"].molecule_id,
                    "conformer_id": item["conformer_id"],
                    "positions": centered.contiguous(),
                }
            )
    return flat


def pack_molecules(graphs: Sequence[GraphCondition], flat: Sequence[dict], checkpoint: str, n_timesteps: int, mode: str, fingerprint: str) -> dict:
    by_id: Dict[int, List[dict]] = {}
    for row in flat:
        by_id.setdefault(int(row["molecule_id"]), []).append(row)
    molecules = []
    for graph in graphs:
        rows = sorted(by_id[graph.molecule_id], key=lambda row: row["conformer_id"])
        positions = torch.stack([row["positions"] for row in rows], dim=0)
        molecules.append(
            {
                "molecule_id": graph.molecule_id,
                "symbols": list(graph.symbols),
                "atom_index": graph.atom_index.long().cpu(),
                "charges": graph.charge.long().cpu(),
                "bond_idxs": graph.bond_idxs.long().cpu(),
                "bond_types": graph.bond_types.long().cpu(),
                "positions": positions,
                "graph_matches_condition": True,
            }
        )
    return {
        "conditioning_status": CONDITIONING_STATUS,
        "conditioning_note": CONDITIONING_NOTE,
        "conditioning_mode": mode,
        "checkpoint": str(checkpoint),
        "n_timesteps": int(n_timesteps),
        "noise_sha1": fingerprint,
        "molecules": molecules,
    }
