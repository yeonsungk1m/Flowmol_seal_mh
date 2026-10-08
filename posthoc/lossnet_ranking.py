#!/usr/bin/env python3
"""Rank loss-net energy against RMSE on graph-conditioned samples.

Prediction-task setup agreed for the SEAL regression loss net:

1. Take molecules from the GEOM test split. Conformers that share atom types,
   charges, and bonds are one molecule.
2. Generate one coordinate sample with the generator checkpoint, keeping atom
   types, charges, and bonds fixed at the test-set graph on every integration
   step. FlowMol has no conditional sampler, so this loop lives here.
3. Gold is the conformer with the smallest Kabsch RMSD. The sample is aligned
   into that conformer's frame.
4. Candidates are the aligned sample plus isotropic coordinate noise at several
   sigma, with the center of mass removed.
5. Score each candidate by RMSE to gold and by each top-k checkpoint's loss
   net. Report pairwise ranking accuracy and Spearman correlation.

The generator is the vector field of --checkpoint. Loss nets default to every
``epoch=*.ckpt`` in that run (the saved top-k), scored on the same candidates.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")

import dgl
import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import spearmanr

from flowmol.data_processing.utils import build_edge_idxs, get_batch_idxs, get_upper_edge_mask
from flowmol.models.flowmol import FlowMol

REPO = Path(__file__).resolve().parents[1]
DEFAULT_RUN = REPO / "runs/runs_fm3/fm3_seal_single_reg_ll1e-4_ew1e-3_6lluffar"
DEFAULT_CHECKPOINT = DEFAULT_RUN / "checkpoints/epoch=6-step=1143122.ckpt"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT,
                   help="Generator checkpoint. Its vector field produces the structures.")
    p.add_argument("--loss_checkpoints", type=Path, nargs="*", default=None,
                   help="Loss nets to score. Default: every epoch=*.ckpt next to --checkpoint.")
    p.add_argument("--data_file", type=Path, default=REPO / "data/geom_full_kekulized/test_data_processed.pt")
    p.add_argument("--group_cache", type=Path, default=REPO / "data/geom_full_kekulized/test_topology_groups.pt")
    p.add_argument("--out_dir", type=Path, default=None)
    p.add_argument("--n_mols", type=int, default=500)
    p.add_argument("--n_timesteps", type=int, default=250)
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--sigmas", type=float, nargs="+", default=[0.05, 0.1, 0.2, 0.4])
    p.add_argument("--n_per_sigma", type=int, default=5)
    p.add_argument("--tie_tol", type=float, default=5e-3,
                   help="Skip pairs whose RMSE differs by at most this many Angstrom.")
    p.add_argument("--min_conformers", type=int, default=2)
    p.add_argument("--max_atoms", type=int, default=80)
    p.add_argument("--index_limit", type=int, default=None,
                   help="Only group the first N conformer rows. Used by --smoke.")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", type=str, default=None)
    p.add_argument("--rebuild_groups", action="store_true")
    p.add_argument("--smoke", action="store_true",
                   help="2 molecules, 4 integration steps, 2 sigmas x 2 noises, generator loss net only.")
    args = p.parse_args()
    if args.smoke:
        args.n_mols = 2
        args.n_timesteps = 4
        args.sigmas = [0.1, 0.4]
        args.n_per_sigma = 2
        args.batch_size = 2
        args.max_atoms = 40
        args.index_limit = args.index_limit or 4000
        if args.out_dir is None:
            args.out_dir = args.checkpoint.parent.parent / "analysis_lossnet_smoke"
    elif args.out_dir is None:
        args.out_dir = args.checkpoint.parent.parent / "analysis_lossnet"
    return args


def kabsch_align(mobile: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Rotate and translate ``mobile`` onto ``target``. Proper rotation only.

    ``rigid_alignment`` in this repo can return a reflection. Ranking uses the
    reflected-free RMSD, so the determinant is corrected here.
    """
    p = mobile - mobile.mean(dim=0, keepdim=True)
    q = target - target.mean(dim=0, keepdim=True)
    h = p.transpose(0, 1) @ q
    u, _, vh = torch.linalg.svd(h)
    v = vh.transpose(0, 1)
    rot = v @ u.transpose(0, 1)
    if torch.det(rot) < 0:
        v = v.clone()
        v[:, -1] *= -1
        rot = v @ u.transpose(0, 1)
    return p @ rot.transpose(0, 1) + target.mean(dim=0, keepdim=True)


def _check_kabsch() -> None:
    target = torch.randn(8, 3)
    rot, _ = torch.linalg.qr(torch.randn(3, 3))
    if torch.det(rot) < 0:
        rot = rot.clone()
        rot[:, 0] *= -1
    mobile = (target - target.mean(0)) @ rot.T + torch.tensor([1.2, -0.4, 0.7])
    err = (kabsch_align(mobile, target) - target).pow(2).sum(-1).mean().sqrt().item()
    if err > 1e-4:
        raise RuntimeError(f"Kabsch self-check failed, RMSD={err}")


def rmsd(mobile: torch.Tensor, target: torch.Tensor) -> float:
    """sqrt(mean_i ||x_i - y_i||^2), matching ``molecule_rmse`` for one molecule."""
    return float((mobile - target).pow(2).sum(-1).mean().sqrt().item())


def topology_key(data: dict, index: int) -> bytes:
    node = data["node_idx_array"]
    edge = data["edge_idx_array"]
    ns, ne = int(node[index, 0]), int(node[index, 1])
    es, ee = int(edge[index, 0]), int(edge[index, 1])
    digest = hashlib.sha1()
    digest.update(data["atom_types"][ns:ne].numpy().tobytes())
    digest.update(data["atom_charges"][ns:ne].numpy().tobytes())
    digest.update(data["bond_idxs"][es:ee].numpy().tobytes())
    digest.update(data["bond_types"][es:ee].numpy().tobytes())
    return digest.digest()


def load_groups(data: dict, cache: Path, index_limit: Optional[int], rebuild: bool) -> List[np.ndarray]:
    n_graphs = int(data["node_idx_array"].shape[0])
    use_cache = index_limit is None and cache.exists() and not rebuild
    if use_cache:
        payload = torch.load(cache, map_location="cpu", weights_only=False)
        if int(payload["n_graphs"]) == n_graphs:
            print(f"loaded {payload['n_groups']} molecule groups from {cache}", flush=True)
            return payload["groups"]
        print(f"group cache does not match {n_graphs} conformers, rebuilding", flush=True)

    n = n_graphs if index_limit is None else min(n_graphs, int(index_limit))
    print(f"grouping {n} conformers by topology", flush=True)
    buckets: Dict[bytes, List[int]] = {}
    started = time.time()
    for index in range(n):
        buckets.setdefault(topology_key(data, index), []).append(index)
        if index and index % 50000 == 0:
            print(f"  grouped {index}/{n} in {time.time() - started:.0f}s", flush=True)
    groups = [np.asarray(v, dtype=np.int32) for v in buckets.values()]
    print(f"  {len(groups)} molecules in {time.time() - started:.0f}s", flush=True)
    if index_limit is None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"n_graphs": n_graphs, "n_groups": len(groups), "groups": groups}, cache)
        print(f"  wrote {cache}", flush=True)
    return groups


def select_molecules(data: dict, groups: Sequence[np.ndarray], args: argparse.Namespace) -> List[dict]:
    node = data["node_idx_array"]
    eligible = []
    for group in groups:
        n_atoms = int(node[int(group[0]), 1] - node[int(group[0]), 0])
        if len(group) >= args.min_conformers and n_atoms <= args.max_atoms and n_atoms >= 3:
            eligible.append(group)
    if len(eligible) < args.n_mols:
        raise RuntimeError(
            f"Need {args.n_mols} molecules with {args.min_conformers}+ conformers "
            f"and <= {args.max_atoms} atoms, found {len(eligible)}."
        )
    rng = np.random.default_rng(args.seed)
    picked = rng.choice(len(eligible), size=args.n_mols, replace=False)
    picked = sorted(int(i) for i in picked)
    molecules = []
    for slot in picked:
        group = eligible[slot]
        molecules.append(conformer_record(data, group))
    print(
        f"selected {len(molecules)} molecules "
        f"(atoms {min(m['n_atoms'] for m in molecules)}-{max(m['n_atoms'] for m in molecules)}, "
        f"conformers {min(m['n_conformers'] for m in molecules)}-{max(m['n_conformers'] for m in molecules)})",
        flush=True,
    )
    return molecules


def conformer_record(data: dict, group: np.ndarray) -> dict:
    node = data["node_idx_array"]
    edge = data["edge_idx_array"]
    first = int(group[0])
    ns, ne = int(node[first, 0]), int(node[first, 1])
    es, ee = int(edge[first, 0]), int(edge[first, 1])
    coords = []
    for index in group.tolist():
        a, b = int(node[index, 0]), int(node[index, 1])
        coords.append(data["positions"][a:b].float().clone())
    return {
        "graph_index": first,
        "n_atoms": int(ne - ns),
        "n_conformers": int(len(group)),
        "atom_types": data["atom_types"][ns:ne].clone(),
        "charges": data["atom_charges"][ns:ne].clone(),
        "bond_idxs": data["bond_idxs"][es:ee].clone(),
        "bond_types": data["bond_types"][es:ee].clone(),
        "conformers": torch.stack(coords, dim=0),
    }


def build_graph(record: dict, model: FlowMol) -> dgl.DGLGraph:
    """Complete graph with gold A, C, E in the training layout (no mask channel)."""
    n_atoms = record["n_atoms"]
    edges = build_edge_idxs(n_atoms)
    adjacency = torch.zeros(n_atoms, n_atoms, dtype=torch.long)
    bond_index = record["bond_idxs"].long()
    bond_type = record["bond_types"].long()
    adjacency[bond_index[:, 0], bond_index[:, 1]] = bond_type
    adjacency[bond_index[:, 1], bond_index[:, 0]] = bond_type
    labels = adjacency[edges[0], edges[1]]

    atom_types = torch.zeros(n_atoms, model.n_atom_types, dtype=torch.float32)
    raw_types = record["atom_types"].float()
    atom_types[:, : raw_types.shape[-1]] = raw_types

    charge_index = record["charges"].long() + 2
    if int(charge_index.min()) < 0 or int(charge_index.max()) >= model.n_atom_charges:
        raise RuntimeError(
            f"Charge outside [-2, {model.n_atom_charges - 3}] at graph {record['graph_index']}"
        )
    charges = F.one_hot(charge_index, num_classes=model.n_atom_charges).float()
    bonds = F.one_hot(labels, num_classes=model.n_bond_types).float()

    graph = dgl.graph((edges[0], edges[1]), num_nodes=n_atoms)
    graph.ndata["a_1_true"] = atom_types
    graph.ndata["c_1_true"] = charges
    graph.edata["e_1_true"] = bonds
    return graph


def fixed_categorical(graph: dgl.DGLGraph, model: FlowMol) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Gold A, C, E as CTMC one-hots, mask channel included and left at zero."""
    field = model.vector_field
    atom_index = graph.ndata["a_1_true"].argmax(dim=-1)
    charge_index = graph.ndata["c_1_true"].argmax(dim=-1)
    bond_index = graph.edata["e_1_true"].argmax(dim=-1)
    atoms = F.one_hot(atom_index, num_classes=field.n_cat_feats["a"] + 1).float()
    charges = F.one_hot(charge_index, num_classes=field.n_cat_feats["c"] + 1).float()
    bonds = F.one_hot(bond_index, num_classes=field.n_cat_feats["e"] + 1).float()
    return atoms, charges, bonds


@torch.no_grad()
def generate_fixed_graph(model: FlowMol, graphs: Sequence[dgl.DGLGraph], n_timesteps: int) -> List[torch.Tensor]:
    """Integrate coordinates from the coordinate prior. A, C, E are reset to gold after every step."""
    if model.parameterization != "ctmc":
        raise NotImplementedError(f"Fixed-graph sampling is implemented for ctmc, got {model.parameterization}")
    device = next(model.parameters()).device
    graph = dgl.batch([g.clone() for g in graphs]).to(device)
    node_batch_idx, edge_batch_idx = get_batch_idxs(graph)
    upper_edge_mask = get_upper_edge_mask(graph)
    graph = model.sample_prior(graph, node_batch_idx, upper_edge_mask)

    atoms, charges, bonds = fixed_categorical(graph, model)
    graph.ndata["x_t"] = graph.ndata["x_0"]
    graph.ndata["a_t"] = atoms
    graph.ndata["c_t"] = charges
    graph.edata["e_t"] = bonds

    field = model.vector_field
    time = torch.linspace(0, 1, n_timesteps, device=device)
    alpha = field.interpolant_scheduler.alpha_t(time)
    alpha_prime = field.interpolant_scheduler.alpha_t_prime(time)
    destination = None
    for step_index in range(1, time.shape[0]):
        graph, destination = field.step(
            graph,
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
            last_step=step_index == time.shape[0] - 1,
        )
        graph.ndata["a_t"] = atoms
        graph.ndata["c_t"] = charges
        graph.edata["e_t"] = bonds

    pieces = torch.split(graph.ndata["x_t"], graph.batch_num_nodes().tolist())
    return [piece.detach() - piece.detach().mean(dim=0, keepdim=True) for piece in pieces]


def nearest_conformer(prediction: torch.Tensor, conformers: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, float, int]:
    """Align ``prediction`` to each conformer. Return aligned sample, gold, RMSD, index."""
    best_rmsd = None
    best = None
    for index in range(conformers.shape[0]):
        gold = conformers[index] - conformers[index].mean(dim=0, keepdim=True)
        aligned = kabsch_align(prediction, gold)
        value = rmsd(aligned, gold)
        if best_rmsd is None or value < best_rmsd:
            best_rmsd = value
            best = (aligned, gold, value, index)
    return best


def make_candidates(
    aligned: torch.Tensor,
    sigmas: Sequence[float],
    n_per_sigma: int,
    generator: torch.Generator,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """(C, N, 3) candidates and (C,) sigma of each. Noise has zero center of mass."""
    sigma_per_candidate = torch.tensor(
        [sigma for sigma in sigmas for _ in range(n_per_sigma)],
        dtype=aligned.dtype,
    )
    noise = torch.randn(
        sigma_per_candidate.shape[0],
        aligned.shape[0],
        3,
        generator=generator,
        dtype=aligned.dtype,
    )
    noise = noise - noise.mean(dim=1, keepdim=True)
    candidates = aligned.unsqueeze(0) + sigma_per_candidate[:, None, None] * noise
    return candidates, sigma_per_candidate


def candidate_rmse(candidates: torch.Tensor, gold: torch.Tensor) -> torch.Tensor:
    return (candidates - gold.unsqueeze(0)).pow(2).sum(dim=-1).mean(dim=-1).sqrt()


@torch.no_grad()
def score_loss_net(
    model: FlowMol,
    graphs: Sequence[dgl.DGLGraph],
    candidates: Sequence[torch.Tensor],
    batch_size: int,
) -> torch.Tensor:
    """Energy of every candidate. Returns (n_molecules, n_candidates)."""
    device = next(model.parameters()).device
    n_candidates = candidates[0].shape[0]
    energies = []
    for start in range(0, len(graphs), batch_size):
        chunk_graphs = graphs[start:start + batch_size]
        chunk_candidates = candidates[start:start + batch_size]
        expanded = []
        positions = []
        for graph, poses in zip(chunk_graphs, chunk_candidates):
            for candidate_index in range(poses.shape[0]):
                expanded.append(graph.clone())
                positions.append(poses[candidate_index])
        batched = dgl.batch(expanded).to(device)
        node_batch_idx, _ = get_batch_idxs(batched)
        coords = torch.cat(positions, dim=0).to(device)
        energy = model.loss_net(**model._loss_net_kwargs(batched, coords, node_batch_idx))
        if energy.dim() != 1:
            raise RuntimeError(f"Expected per-molecule energy, got {tuple(energy.shape)}")
        energies.append(energy.detach().cpu().reshape(len(chunk_graphs), n_candidates))
    return torch.cat(energies, dim=0)


def load_loss_net_weights(model: FlowMol, checkpoint: Path, device: torch.device) -> None:
    payload = torch.load(checkpoint, map_location=device, weights_only=False)
    state = payload["state_dict"] if isinstance(payload, dict) and "state_dict" in payload else payload
    prefix = "loss_net."
    weights = {key[len(prefix):]: value for key, value in state.items() if key.startswith(prefix)}
    if not weights:
        raise RuntimeError(f"{checkpoint} has no loss_net weights")
    model.loss_net.load_state_dict(weights, strict=True)


def pair_scores(
    energy: torch.Tensor,
    violation: torch.Tensor,
    sigma: torch.Tensor,
    tie_tol: float,
) -> dict:
    """Pooled and per-molecule pairwise accuracy, split into same-sigma and cross-sigma."""
    _, n_candidates = energy.shape
    left, right = torch.triu_indices(n_candidates, n_candidates, offset=1)
    delta_energy = energy[:, left] - energy[:, right]
    delta_rmse = violation[:, left] - violation[:, right]
    tie = delta_rmse.abs() <= tie_tol
    agree = (torch.sign(delta_energy) == torch.sign(delta_rmse)).to(delta_energy.dtype)
    score = torch.where(delta_energy == 0, torch.full_like(agree, 0.5), agree)
    usable = ~tie
    same = sigma[left] == sigma[right]

    def pack(mask: torch.Tensor) -> dict:
        weight = mask.to(score.dtype)
        correct = float((score * weight).sum().item())
        valid = float(weight.sum().item())
        per_mol_denom = weight.sum(dim=-1)
        per_mol = (score * weight).sum(dim=-1) / per_mol_denom.clamp(min=1)
        per_mol = torch.where(per_mol_denom > 0, per_mol, torch.full_like(per_mol, float("nan")))
        finite = per_mol[torch.isfinite(per_mol)]
        return {
            "accuracy": correct / valid if valid else float("nan"),
            "mean_per_molecule": float(finite.mean().item()) if finite.numel() else float("nan"),
            "n_pairs": int(valid),
            "n_molecules": int(finite.numel()),
        }

    same_mask = usable & same.unsqueeze(0)
    cross_mask = usable & ~same.unsqueeze(0)
    by_sigma = {}
    for value in sigma.unique(sorted=True).tolist():
        columns = sigma == value
        by_sigma[f"{value:g}"] = pair_scores_block(energy[:, columns], violation[:, columns], tie_tol)
    return {
        "all": pack(usable),
        "same_sigma": pack(same_mask),
        "cross_sigma": pack(cross_mask),
        "per_sigma": by_sigma,
    }


def pair_scores_block(energy: torch.Tensor, violation: torch.Tensor, tie_tol: float) -> dict:
    n_candidates = energy.shape[1]
    if n_candidates < 2:
        return {"accuracy": float("nan"), "n_pairs": 0}
    left, right = torch.triu_indices(n_candidates, n_candidates, offset=1)
    delta_energy = energy[:, left] - energy[:, right]
    delta_rmse = violation[:, left] - violation[:, right]
    tie = delta_rmse.abs() <= tie_tol
    agree = (torch.sign(delta_energy) == torch.sign(delta_rmse)).to(delta_energy.dtype)
    score = torch.where(delta_energy == 0, torch.full_like(agree, 0.5), agree)
    weight = (~tie).to(score.dtype)
    correct = float((score * weight).sum().item())
    valid = float(weight.sum().item())
    return {"accuracy": correct / valid if valid else float("nan"), "n_pairs": int(valid)}


def spearman_stats(energy: torch.Tensor, violation: torch.Tensor) -> dict:
    values = []
    for row in range(energy.shape[0]):
        rmse_row = violation[row].numpy()
        energy_row = energy[row].numpy()
        if np.std(rmse_row) < 1e-8 or np.std(energy_row) < 1e-8:
            continue
        rho, _ = spearmanr(rmse_row, energy_row)
        if np.isfinite(rho):
            values.append(float(rho))
    if not values:
        return {"mean": float("nan"), "median": float("nan"), "n_molecules": 0}
    array = np.asarray(values)
    return {
        "mean": float(array.mean()),
        "median": float(np.median(array)),
        "n_molecules": int(array.size),
    }


def loss_checkpoint_list(args: argparse.Namespace) -> List[Path]:
    if args.smoke:
        return [args.checkpoint]
    if args.loss_checkpoints:
        return list(args.loss_checkpoints)
    found = sorted((args.checkpoint.parent).glob("epoch=*.ckpt"))
    if not found:
        raise FileNotFoundError(f"No epoch=*.ckpt next to {args.checkpoint}")
    return found


def main() -> None:
    args = parse_args()
    _check_kabsch()
    torch.manual_seed(args.seed)
    device = torch.device(args.device or ("cuda:0" if torch.cuda.is_available() else "cpu"))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    print(f"device={device} smoke={args.smoke} out={args.out_dir}", flush=True)

    data = torch.load(args.data_file, map_location="cpu", weights_only=False)
    groups = load_groups(data, args.group_cache, args.index_limit, args.rebuild_groups)
    molecules = select_molecules(data, groups, args)
    del data

    print(f"loading generator {args.checkpoint}", flush=True)
    model = FlowMol.load_from_checkpoint(args.checkpoint, map_location=device)
    model = model.to(device).eval()
    graphs = [build_graph(record, model) for record in molecules]

    predictions = []
    started = time.time()
    for start in range(0, len(graphs), args.batch_size):
        chunk = graphs[start:start + args.batch_size]
        predictions.extend(generate_fixed_graph(model, chunk, args.n_timesteps))
        print(
            f"  generated {len(predictions)}/{len(graphs)} in {time.time() - started:.0f}s",
            flush=True,
        )

    aligned_rows = []
    gold_rows = []
    pred_rmsd = []
    gold_index = []
    for record, prediction in zip(molecules, predictions):
        aligned, gold, value, index = nearest_conformer(prediction.cpu(), record["conformers"])
        aligned_rows.append(aligned)
        gold_rows.append(gold)
        pred_rmsd.append(value)
        gold_index.append(index)
    pred_rmsd_tensor = torch.tensor(pred_rmsd)
    print(
        f"prediction RMSD to nearest conformer: "
        f"median {pred_rmsd_tensor.median().item():.3f}  mean {pred_rmsd_tensor.mean().item():.3f}",
        flush=True,
    )

    noise_generator = torch.Generator().manual_seed(args.seed + 1)
    candidates = []
    rmse_rows = []
    sigma = None
    for aligned, gold in zip(aligned_rows, gold_rows):
        poses, sigma = make_candidates(aligned, args.sigmas, args.n_per_sigma, noise_generator)
        candidates.append(poses)
        rmse_rows.append(candidate_rmse(poses, gold))
    rmse = torch.stack(rmse_rows, dim=0)

    summaries = {}
    energies = {}
    for checkpoint in loss_checkpoint_list(args):
        name = checkpoint.name
        print(f"scoring loss net {name}", flush=True)
        load_loss_net_weights(model, checkpoint, device)
        model.loss_net.eval()
        energy = score_loss_net(model, graphs, candidates, args.batch_size)
        energies[name] = energy
        summaries[name] = {
            "checkpoint": str(checkpoint),
            "pairwise": pair_scores(energy, rmse, sigma, args.tie_tol),
            "spearman": spearman_stats(energy, rmse),
        }
        block = summaries[name]
        print(
            f"  pairwise all {block['pairwise']['all']['accuracy']:.3f}  "
            f"same-sigma {block['pairwise']['same_sigma']['accuracy']:.3f}  "
            f"cross-sigma {block['pairwise']['cross_sigma']['accuracy']:.3f}  "
            f"spearman {block['spearman']['mean']:.3f}",
            flush=True,
        )

    result = {
        "generator_checkpoint": str(args.checkpoint),
        "n_molecules": len(molecules),
        "n_timesteps": args.n_timesteps,
        "sigmas": list(args.sigmas),
        "n_per_sigma": args.n_per_sigma,
        "tie_tol": args.tie_tol,
        "seed": args.seed,
        "smoke": args.smoke,
        "prediction_rmsd_to_nearest_conformer": {
            "median": float(pred_rmsd_tensor.median().item()),
            "mean": float(pred_rmsd_tensor.mean().item()),
        },
        "loss_nets": summaries,
    }
    summary_path = args.out_dir / "summary.json"
    arrays_path = args.out_dir / "candidates.pt"
    summary_path.write_text(json.dumps(result, indent=2))
    torch.save(
        {
            "rmse": rmse,
            "sigma": sigma,
            "energy": energies,
            "prediction_rmsd": pred_rmsd_tensor,
            "gold_conformer_index": torch.tensor(gold_index),
            "graph_index": torch.tensor([m["graph_index"] for m in molecules]),
            "n_conformers": torch.tensor([m["n_conformers"] for m in molecules]),
            "n_atoms": torch.tensor([m["n_atoms"] for m in molecules]),
        },
        arrays_path,
    )
    print(f"wrote {summary_path}", flush=True)
    print(f"wrote {arrays_path}", flush=True)


if __name__ == "__main__":
    main()
