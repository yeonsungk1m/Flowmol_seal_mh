"""Same-sample RMSD bins.

A generated conformer is one draw of one graph. Two runs are compared only when
they share ``(molecule_id, conformer_id)`` and both minimum RMSDs fall in the
same bin. Other draws are discarded. Bin widths are 0.3, 0.5, and 1.0 Å.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np

from analyze_rmsd_bins import STRUCTURAL_KEYS, _mean_ci, assign_bin


def width_edges(width: float, max_rmsd: float) -> List[Tuple[float, float]]:
    width = float(width)
    max_rmsd = float(max_rmsd)
    if width <= 0 or max_rmsd <= 0:
        raise ValueError(f"Bin width and max RMSD must be positive, got {width}, {max_rmsd}")
    edges = []
    left = 0.0
    while left + width <= max_rmsd + 1e-8:
        edges.append((round(left, 10), round(left + width, 10)))
        left = round(left + width, 10)
    if left < max_rmsd - 1e-8:
        edges.append((left, round(max_rmsd, 10)))
    return edges


def _index_rows(rows: Sequence[dict]) -> Dict[tuple, dict]:
    indexed = {}
    for row in rows:
        indexed[(int(row["molecule_id"]), int(row["conformer_id"]))] = row
    return indexed


def same_sample_pairs(reference_rows: Sequence[dict], other_rows: Sequence[dict], reference_name: str, other_name: str):
    reference = _index_rows(reference_rows)
    other = _index_rows(other_rows)
    pairs = []
    excluded = []
    for key in sorted(set(reference) & set(other)):
        left = reference[key]
        right = other[key]
        pair = {
            "molecule_id": key[0],
            "conformer_id": key[1],
            "reference_rmsd": float(left["min_rmsd"]),
            "other_rmsd": float(right["min_rmsd"]),
        }
        for metric in STRUCTURAL_KEYS:
            pair[f"reference_{metric}"] = left[metric]
            pair[f"other_{metric}"] = right[metric]
        pairs.append(pair)
    for key in sorted(set(reference) - set(other)):
        excluded.append(
            {
                "molecule_id": key[0],
                "conformer_id": key[1],
                "reason": f"missing {other_name} conformer",
                "reference_rmsd": float(reference[key]["min_rmsd"]),
                "other_rmsd": "",
            }
        )
    for key in sorted(set(other) - set(reference)):
        excluded.append(
            {
                "molecule_id": key[0],
                "conformer_id": key[1],
                "reason": f"missing {reference_name} conformer",
                "reference_rmsd": "",
                "other_rmsd": float(other[key]["min_rmsd"]),
            }
        )
    return pairs, excluded


def keep_same_bin(pairs: Sequence[dict], edges: Sequence[Tuple[float, float]]) -> tuple:
    kept = []
    excluded = []
    for pair in pairs:
        left_bin = assign_bin(float(pair["reference_rmsd"]), edges)
        right_bin = assign_bin(float(pair["other_rmsd"]), edges)
        if left_bin >= 0 and left_bin == right_bin:
            kept.append({**pair, "bin_index": left_bin})
        else:
            reason = "above max RMSD" if left_bin < 0 or right_bin < 0 else "different RMSD bin"
            excluded.append(
                {
                    "molecule_id": pair["molecule_id"],
                    "conformer_id": pair["conformer_id"],
                    "reason": reason,
                    "reference_rmsd": pair["reference_rmsd"],
                    "other_rmsd": pair["other_rmsd"],
                    "reference_bin": left_bin,
                    "other_bin": right_bin,
                }
            )
    return kept, excluded


def aggregate_bins(pairs: Sequence[dict], edges, z_value: float, min_samples: int) -> List[dict]:
    rows = []
    for index, (left, right) in enumerate(edges):
        members = [pair for pair in pairs if int(pair["bin_index"]) == index]
        record = {
            "bin_index": index,
            "bin_left": left,
            "bin_right": right,
            "bin_label": f"{left:g}–{right:g}",
            "n_pairs": len(members),
            "n_molecules": len({int(pair["molecule_id"]) for pair in members}),
            "small_sample": len(members) < min_samples,
        }
        for prefix in ("reference", "other"):
            values = [pair[f"{prefix}_rmsd"] for pair in members]
            mean, ci, count = _mean_ci(np.asarray(values, dtype=np.float64), z_value) if members else (float("nan"), float("nan"), 0)
            record[f"{prefix}_rmsd"] = mean
            record[f"{prefix}_rmsd_ci"] = ci
            record[f"{prefix}_rmsd_n"] = count
            for metric in STRUCTURAL_KEYS:
                metric_values = [pair[f"{prefix}_{metric}"] for pair in members]
                mean, ci, count = (
                    _mean_ci(np.asarray(metric_values, dtype=np.float64), z_value)
                    if members
                    else (float("nan"), float("nan"), 0)
                )
                record[f"{prefix}_{metric}"] = mean
                record[f"{prefix}_{metric}_ci"] = ci
                record[f"{prefix}_{metric}_n"] = count
        rows.append(record)
    return rows


def bin_comparison(reference_rows, other_rows, reference_name: str, other_name: str, width: float, max_rmsd: float, z_value: float, min_samples: int):
    edges = width_edges(width, max_rmsd)
    pairs, missing = same_sample_pairs(reference_rows, other_rows, reference_name, other_name)
    kept, discarded = keep_same_bin(pairs, edges)
    rows = aggregate_bins(kept, edges, z_value, min_samples)
    for row in rows:
        row["bin_width"] = width
        row["reference"] = reference_name
        row["other"] = other_name
    return {
        "edges": edges,
        "rows": rows,
        "kept": kept,
        "excluded": missing + discarded,
        "n_pairs": len(pairs),
        "n_kept": len(kept),
    }


METRICS = (
    ("bond_length_mae", "Bond length MAE (Å)", "Bond length"),
    ("bond_angle_mae", "Bond angle MAE (deg)", "Bond angle"),
    ("torsion_error", "Torsion error (deg)", "Torsion"),
    ("steric_clash_rate", "Steric clash rate", "Steric clash"),
)


def plot_width(result: dict, path: Path, reference_label: str, other_label: str, reference_style: dict, other_style: dict, plot_cfg: dict) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = result["rows"]
    labels = [row["bin_label"] for row in rows]
    centers = [0.5 * (float(row["bin_left"]) + float(row["bin_right"])) for row in rows]
    figure, axes = plt.subplots(1, len(METRICS), figsize=(6.2 * len(METRICS), 4.6), sharex=True)
    for axis, (key, ylabel, title) in zip(axes, METRICS):
        for prefix, label, style in (
            ("reference", reference_label, reference_style),
            ("other", other_label, other_style),
        ):
            mean = np.asarray([row[f"{prefix}_{key}"] for row in rows], dtype=np.float64)
            ci = np.asarray([row[f"{prefix}_{key}_ci"] for row in rows], dtype=np.float64)
            axis.errorbar(
                centers,
                mean,
                yerr=ci,
                label=label,
                color=style["color"],
                marker=style["marker"],
                linewidth=2.2,
                markersize=6,
                capsize=3,
            )
        if plot_cfg.get("annotate_small_bins", True):
            for center, row in zip(centers, rows):
                if int(row["n_pairs"]) == 0:
                    continue
                axis.annotate(
                    f"n={int(row['n_pairs'])}",
                    (center, 0),
                    xycoords=("data", "axes fraction"),
                    textcoords="offset points",
                    xytext=(0, 4),
                    ha="center",
                    va="bottom",
                    fontsize=8,
                    color="#444444",
                )
        axis.set_title(title)
        axis.set_xlabel("RMSD (Å)")
        axis.set_ylabel(ylabel)
        axis.set_xticks(centers)
        axis.set_xticklabels(labels, rotation=45, ha="right")
        axis.grid(True, linestyle="--", linewidth=0.6, alpha=0.45)
        axis.legend()
    figure.suptitle(
        f"Same sample, same RMSD bin, width {result['rows'][0]['bin_width']:g} Å "
        f"({result['n_kept']}/{result['n_pairs']} kept)"
    )
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=int(plot_cfg.get("dpi", 200)), bbox_inches="tight")
    figure.savefig(path.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(figure)
