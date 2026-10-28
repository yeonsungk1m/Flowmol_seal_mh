#!/usr/bin/env python3
"""Coordinate GBI on every generated conformer, then ensemble AMR at each step."""

from __future__ import annotations

import sys
from pathlib import Path

import dgl
import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from flowmol.analysis.gbi import gbi_step_positions  # noqa: E402
from flowmol.data_processing.utils import build_edge_idxs  # noqa: E402
from evaluate_conformers import (  # noqa: E402
    coverage_and_amr,
    heavy_indices,
    kabsch_rmsd_matrix,
    symmetry_rmsd_matrix,
)
from structural_metrics import build_geometry_index, geometry_errors  # noqa: E402


STRUCTURAL = ("bond_length_mae", "bond_angle_mae", "torsion_error", "steric_clash_rate")


def graph_from_record(model, molecule: dict, positions: torch.Tensor) -> dgl.DGLGraph:
    n_atoms = int(molecule["atom_index"].shape[0])
    src, dst = build_edge_idxs(n_atoms)
    adjacency = torch.zeros(n_atoms, n_atoms, dtype=torch.long)
    bond_idxs = molecule["bond_idxs"].long()
    bond_types = molecule["bond_types"].long()
    if bond_idxs.numel():
        adjacency[bond_idxs[:, 0], bond_idxs[:, 1]] = bond_types
        adjacency[bond_idxs[:, 1], bond_idxs[:, 0]] = bond_types
    labels = adjacency[src, dst]
    atom_index = molecule["atom_index"].long()
    charge_index = molecule["charges"].long() + 2
    graph = dgl.graph((src, dst), num_nodes=n_atoms)
    graph.ndata["x_1"] = positions.float().cpu()
    graph.ndata["a_1"] = F.one_hot(atom_index, num_classes=int(model.n_atom_types)).float()
    graph.ndata["c_1"] = F.one_hot(charge_index, num_classes=int(model.n_atom_charges)).float()
    graph.edata["e_1"] = F.one_hot(labels, num_classes=int(model.n_bond_types)).float()
    return graph


def _split_positions(graph: dgl.DGLGraph, positions: torch.Tensor) -> list:
    counts = [int(count) for count in graph.batch_num_nodes()]
    return [piece.detach().cpu() for piece in torch.split(positions.detach().cpu(), counts)]


def run_gbi_molecule(model, molecule: dict, num_iters: int, eps: float, batch_size: int, device: torch.device) -> list:
    """Return positions at steps 0..num_iters, each array shaped [n_conformers, n_atoms, 3]."""
    initial = molecule["positions"].float().cpu()
    n_conformers = int(initial.shape[0])
    steps = [[] for _ in range(num_iters + 1)]
    for start in range(0, n_conformers, batch_size):
        chunk = initial[start : start + batch_size]
        graphs = [graph_from_record(model, molecule, chunk[index]) for index in range(chunk.shape[0])]
        graph = dgl.batch(graphs).to(device)
        positions = graph.ndata["x_1"].detach()
        collected = [_split_positions(graph, positions)]
        for _ in range(num_iters):
            positions, _info = gbi_step_positions(model, graph, positions, eps=float(eps))
            collected.append(_split_positions(graph, positions))
        for step, pieces in enumerate(collected):
            steps[step].extend(piece.numpy() for piece in pieces)
    return [np.stack(pieces, axis=0) for pieces in steps]


def _rmsd_matrix(generated, gold, molecule, metrics_cfg):
    symbols = list(molecule["symbols"])
    heavy = heavy_indices(symbols) if metrics_cfg.get("heavy_atoms_only", True) else np.arange(len(symbols))
    mode = str(metrics_cfg["rmsd_mode"])
    if mode == "kabsch":
        return kabsch_rmsd_matrix(generated, gold, heavy)
    if mode == "symmetry":
        primary, _fallback, _used = symmetry_rmsd_matrix(
            generated,
            gold,
            symbols,
            np.asarray(molecule["charges"]),
            np.asarray(molecule["bond_idxs"]),
            np.asarray(molecule["bond_types"]),
            heavy,
            int(metrics_cfg.get("max_symmetry_matches", 10000)),
        )
        return primary
    raise ValueError(f"rmsd_mode must be symmetry or kabsch, got {mode!r}")


def _mean_errors(generated, gold, pairs, geometry, clash_scale: float) -> dict:
    totals = {key: [] for key in STRUCTURAL}
    for generated_index, gold_index in pairs:
        errors = geometry_errors(generated[generated_index], gold[gold_index], geometry, clash_scale)
        for key in STRUCTURAL:
            totals[key].append(errors[key])
    means = {}
    for key, values in totals.items():
        finite = np.asarray(values, dtype=np.float64)
        finite = finite[np.isfinite(finite)]
        means[key] = float(finite.mean()) if finite.size else float("nan")
    return means


def score_step(generated_positions, gold_positions, molecule: dict, metrics_cfg: dict) -> dict:
    """Recall is over gold conformers. Precision is over generated conformers."""
    rmsd = _rmsd_matrix(generated_positions, gold_positions, molecule, metrics_cfg)
    scores = coverage_and_amr(rmsd, float(metrics_cfg["rmsd_threshold"]))
    geometry = build_geometry_index(
        len(molecule["symbols"]),
        np.asarray(molecule["bond_idxs"]),
        np.asarray(molecule["bond_types"]),
        molecule["symbols"],
        clash_min_distance=int(metrics_cfg["clash_min_graph_distance"]),
    )
    nearest_gold = rmsd.argmin(axis=1)
    nearest_generated = rmsd.argmin(axis=0)
    precision_pairs = [(index, int(nearest_gold[index])) for index in range(rmsd.shape[0])]
    recall_pairs = [(int(nearest_generated[index]), index) for index in range(rmsd.shape[1])]
    precision = _mean_errors(
        generated_positions,
        gold_positions,
        precision_pairs,
        geometry,
        float(metrics_cfg["clash_scale"]),
    )
    recall = _mean_errors(
        generated_positions,
        gold_positions,
        recall_pairs,
        geometry,
        float(metrics_cfg["clash_scale"]),
    )
    row = {
        "recall_coverage": scores["cov_r"],
        "precision_coverage": scores["cov_p"],
        "recall_amr": scores["amr_r"],
        "precision_amr": scores["amr_p"],
        "n_generated": scores["n_generated"],
        "n_gold": scores["n_gold"],
    }
    for key in STRUCTURAL:
        row[f"recall_{key}"] = recall[key]
        row[f"precision_{key}"] = precision[key]
    return row


def score_trajectory(molecule: dict, gold: dict, trajectory: list, metrics_cfg: dict) -> list:
    gold_positions = np.asarray(gold["positions"], dtype=np.float64)
    rows = []
    for step, positions in enumerate(trajectory):
        row = score_step(np.asarray(positions, dtype=np.float64), gold_positions, molecule, metrics_cfg)
        row["molecule_id"] = int(molecule["molecule_id"])
        row["step"] = step
        rows.append(row)
    return rows


def summarize_steps(rows: list) -> list:
    steps = sorted({int(row["step"]) for row in rows})
    metric_keys = [
        "recall_coverage",
        "precision_coverage",
        "recall_amr",
        "precision_amr",
    ]
    for key in STRUCTURAL:
        metric_keys.extend((f"recall_{key}", f"precision_{key}"))
    summary = []
    for step in steps:
        members = [row for row in rows if int(row["step"]) == step]
        record = {"step": step, "n_molecules": len(members)}
        for key in metric_keys:
            values = np.asarray([row[key] for row in members], dtype=np.float64)
            finite = values[np.isfinite(values)]
            record[key] = float(finite.mean()) if finite.size else float("nan")
        summary.append(record)
    return summary


def plot_gbi(summaries: dict, path: Path, plot_cfg: dict) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    panels = (
        ("recall_amr", "Recall AMR (Å)"),
        ("precision_amr", "Precision AMR (Å)"),
        ("recall_bond_length_mae", "Recall bond length MAE (Å)"),
        ("precision_bond_length_mae", "Precision bond length MAE (Å)"),
        ("recall_bond_angle_mae", "Recall bond angle MAE (deg)"),
        ("precision_torsion_error", "Precision torsion error (deg)"),
    )
    figure, axes = plt.subplots(2, 3, figsize=(12.5, 7.0))
    for axis, (key, ylabel) in zip(axes.ravel(), panels):
        for name, summary in summaries.items():
            style = summary["style"]
            axis.plot(
                [row["step"] for row in summary["rows"]],
                [row[key] for row in summary["rows"]],
                label=summary["label"],
                color=style["color"],
                marker=style["marker"],
                linewidth=2.2,
            )
        axis.set_xlabel("GBI step")
        axis.set_ylabel(ylabel)
        axis.grid(True, linestyle="--", linewidth=0.6, alpha=0.45)
        axis.legend()
    figure.suptitle("GBI on every generated conformer")
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=int(plot_cfg.get("dpi", 200)), bbox_inches="tight")
    figure.savefig(path.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(figure)
