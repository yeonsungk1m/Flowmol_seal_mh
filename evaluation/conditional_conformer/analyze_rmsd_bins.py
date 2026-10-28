"""RMSD-bin comparisons.

The default pairing keeps the same ``(molecule_id, conformer_id)`` draw, which
is the same graph and the same shared noise. A pair enters a bin only when
both ground-truth RMSDs fall in that bin, so the two models have the same n.
"""

from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import numpy as np


STRUCTURAL_KEYS = (
    "bond_length_mae",
    "bond_angle_mae",
    "torsion_error",
    "steric_clash_rate",
)


def bin_edges(edges: Sequence[float]) -> List[Tuple[float, float]]:
    values = [float(v) for v in edges]
    if len(values) < 2 or any(b <= a for a, b in zip(values, values[1:])):
        raise ValueError(f"RMSD bin edges must be strictly increasing, got {values}")
    return list(zip(values[:-1], values[1:]))


def bin_label(left: float, right: float) -> str:
    return f"{left:.1f}–{right:.1f}"


def assign_bin(value: float, edges: Sequence[Tuple[float, float]]) -> int:
    """Left-closed bins. The last bin is right-closed. Values outside are -1."""
    if not np.isfinite(value):
        return -1
    last = len(edges) - 1
    for index, (left, right) in enumerate(edges):
        if index == last:
            if left <= value <= right:
                return index
        elif left <= value < right:
            return index
    return -1


def _mean_ci(values: np.ndarray, z_value: float) -> Tuple[float, float, int]:
    finite = np.asarray(values, dtype=np.float64)
    finite = finite[np.isfinite(finite)]
    count = int(finite.size)
    if count == 0:
        return float("nan"), float("nan"), 0
    mean = float(finite.mean())
    if count < 2:
        return mean, float("nan"), count
    sem = float(finite.std(ddof=1) / np.sqrt(count))
    return mean, float(z_value) * sem, count


def global_bin_rows(
    conformer_rows: Sequence[dict],
    model_name: str,
    edges: Sequence[Tuple[float, float]],
    z_value: float,
    min_samples: int,
) -> List[dict]:
    """One row per non-empty bin. Empty bins are not filled."""
    grouped = {index: [] for index in range(len(edges))}
    overflow = []
    for row in conformer_rows:
        index = assign_bin(float(row["min_rmsd"]), edges)
        if index < 0:
            overflow.append(row)
        else:
            grouped[index].append(row)
    rows = []
    for index, (left, right) in enumerate(edges):
        members = grouped[index]
        if not members:
            continue
        record = _aggregate(members, z_value, min_samples)
        record.update(
            {
                "analysis": "global",
                "model": model_name,
                "bin_index": index,
                "bin_left": left,
                "bin_right": right,
                "bin_label": bin_label(left, right),
                "n_conformers": len(members),
                "n_molecules": len({int(row["molecule_id"]) for row in members}),
                "n_pairs": "",
            }
        )
        rows.append(record)
    if overflow:
        values = np.asarray([float(row["min_rmsd"]) for row in overflow], dtype=np.float64)
        rows.append(
            {
                "analysis": "global",
                "model": model_name,
                "bin_index": -1,
                "bin_left": edges[-1][1],
                "bin_right": "",
                "bin_label": f">={edges[-1][1]:.1f}",
                "n_conformers": len(overflow),
                "n_molecules": len({int(row["molecule_id"]) for row in overflow}),
                "n_pairs": "",
                "mean_rmsd": float(values.mean()),
                "small_sample": len(overflow) < min_samples,
                "overflow": True,
            }
        )
    return rows


def _aggregate(members: Sequence[dict], z_value: float, min_samples: int) -> dict:
    rmsd_mean, _, _ = _mean_ci(np.asarray([row["min_rmsd"] for row in members], dtype=np.float64), z_value)
    record = {
        "mean_rmsd": rmsd_mean,
        "small_sample": len(members) < min_samples,
        "overflow": False,
    }
    for key in STRUCTURAL_KEYS:
        mean, ci, count = _mean_ci(np.asarray([row[key] for row in members], dtype=np.float64), z_value)
        record[key] = mean
        record[f"{key}_ci"] = ci
        record[f"{key}_n"] = count
    return record


def _pair_record(baseline: dict, seal: dict) -> dict:
    difference = abs(float(baseline["min_rmsd"]) - float(seal["min_rmsd"]))
    pair = {
        "molecule_id": int(baseline["molecule_id"]),
        "baseline_conformer_id": int(baseline["conformer_id"]),
        "seal_conformer_id": int(seal["conformer_id"]),
        "baseline_rmsd": float(baseline["min_rmsd"]),
        "seal_rmsd": float(seal["min_rmsd"]),
        "abs_rmsd_diff": float(difference),
        "mean_rmsd": float(0.5 * (float(baseline["min_rmsd"]) + float(seal["min_rmsd"]))),
    }
    for key in STRUCTURAL_KEYS:
        pair[f"baseline_{key}"] = baseline[key]
        pair[f"seal_{key}"] = seal[key]
        base = baseline[key]
        other = seal[key]
        if np.isfinite(base) and np.isfinite(other):
            pair[f"{key}_diff"] = float(other) - float(base)
        else:
            pair[f"{key}_diff"] = float("nan")
    return pair


def same_sample_pairs(
    baseline_rows: Sequence[dict],
    seal_rows: Sequence[dict],
) -> Dict[str, list]:
    """Join Baseline and SEAL on the shared (molecule, noise) index."""
    by_baseline = {(int(row["molecule_id"]), int(row["conformer_id"])): row for row in baseline_rows}
    by_seal = {(int(row["molecule_id"]), int(row["conformer_id"])): row for row in seal_rows}
    pairs = [_pair_record(by_baseline[key], by_seal[key]) for key in sorted(set(by_baseline) & set(by_seal))]
    unmatched = []
    for molecule_id, conformer_id in sorted(set(by_baseline) - set(by_seal)):
        unmatched.append(
            {
                "molecule_id": molecule_id,
                "conformer_id": conformer_id,
                "reason": "missing SEAL-3DS conformer",
                "baseline_rmsd": float(by_baseline[(molecule_id, conformer_id)]["min_rmsd"]),
                "seal_rmsd": "",
            }
        )
    for molecule_id, conformer_id in sorted(set(by_seal) - set(by_baseline)):
        unmatched.append(
            {
                "molecule_id": molecule_id,
                "conformer_id": conformer_id,
                "reason": "missing baseline conformer",
                "baseline_rmsd": "",
                "seal_rmsd": float(by_seal[(molecule_id, conformer_id)]["min_rmsd"]),
            }
        )
    return {"pairs": pairs, "unmatched": unmatched}


def keep_same_bin_pairs(
    pairs: Sequence[dict],
    edges: Sequence[Tuple[float, float]],
) -> Dict[str, list]:
    """Keep a same-sample pair only when both RMSDs land in one finite bin."""
    kept = []
    excluded = []
    overflow = []
    for pair in pairs:
        baseline_bin = assign_bin(float(pair["baseline_rmsd"]), edges)
        seal_bin = assign_bin(float(pair["seal_rmsd"]), edges)
        record = dict(pair)
        if baseline_bin >= 0 and baseline_bin == seal_bin:
            record["bin_index"] = baseline_bin
            kept.append(record)
        elif baseline_bin < 0 and seal_bin < 0:
            record["bin_index"] = -1
            overflow.append(record)
        else:
            record["bin_index"] = ""
            excluded.append(
                {
                    "molecule_id": pair["molecule_id"],
                    "conformer_id": pair["baseline_conformer_id"],
                    "reason": "same sample, different RMSD bins",
                    "baseline_rmsd": pair["baseline_rmsd"],
                    "seal_rmsd": pair["seal_rmsd"],
                }
            )
    return {"pairs": kept, "overflow": overflow, "unmatched": excluded}


def match_one_molecule(
    baseline_rows: Sequence[dict],
    seal_rows: Sequence[dict],
    tolerance: float,
) -> List[dict]:
    """Greedy unique matching by absolute ground-truth RMSD difference."""
    candidates = []
    for baseline in baseline_rows:
        for seal in seal_rows:
            difference = abs(float(baseline["min_rmsd"]) - float(seal["min_rmsd"]))
            if difference <= tolerance:
                candidates.append((difference, baseline, seal))
    candidates.sort(key=lambda item: (item[0], int(item[1]["conformer_id"]), int(item[2]["conformer_id"])))
    used_baseline = set()
    used_seal = set()
    chosen = []
    for difference, baseline, seal in candidates:
        baseline_id = int(baseline["conformer_id"])
        seal_id = int(seal["conformer_id"])
        if baseline_id in used_baseline or seal_id in used_seal:
            continue
        used_baseline.add(baseline_id)
        used_seal.add(seal_id)
        chosen.append(_pair_record(baseline, seal))
    return chosen


def match_all(
    baseline_rows: Sequence[dict],
    seal_rows: Sequence[dict],
    tolerance: float,
) -> Dict[str, list]:
    by_baseline: Dict[int, List[dict]] = {}
    by_seal: Dict[int, List[dict]] = {}
    for row in baseline_rows:
        by_baseline.setdefault(int(row["molecule_id"]), []).append(row)
    for row in seal_rows:
        by_seal.setdefault(int(row["molecule_id"]), []).append(row)
    molecule_ids = sorted(set(by_baseline) & set(by_seal))
    pairs = []
    unmatched = []
    for molecule_id in molecule_ids:
        chosen = match_one_molecule(by_baseline[molecule_id], by_seal[molecule_id], tolerance)
        if not chosen:
            unmatched.append(
                {
                    "molecule_id": molecule_id,
                    "reason": "no conformer pair within RMSD tolerance",
                    "n_baseline": len(by_baseline[molecule_id]),
                    "n_seal": len(by_seal[molecule_id]),
                }
            )
            continue
        pairs.extend(chosen)
    only_baseline = sorted(set(by_baseline) - set(by_seal))
    only_seal = sorted(set(by_seal) - set(by_baseline))
    for molecule_id in only_baseline:
        unmatched.append({"molecule_id": molecule_id, "reason": "missing SEAL-3DS conformers"})
    for molecule_id in only_seal:
        unmatched.append({"molecule_id": molecule_id, "reason": "missing baseline conformers"})
    return {"pairs": pairs, "unmatched": unmatched}


def matched_bin_rows(
    pairs: Sequence[dict],
    edges: Sequence[Tuple[float, float]],
    z_value: float,
    min_samples: int,
) -> List[dict]:
    """Bin pairs by a shared bin index, or by the mean RMSD if that is missing."""
    grouped = {index: [] for index in range(len(edges))}
    for pair in pairs:
        if pair.get("bin_index") not in ("", None):
            index = int(pair["bin_index"])
        else:
            index = assign_bin(float(pair["mean_rmsd"]), edges)
        if index >= 0:
            grouped[index].append(pair)
    rows = []
    for index, (left, right) in enumerate(edges):
        members = grouped[index]
        if not members:
            continue
        record = {
            "analysis": "same_sample",
            "bin_index": index,
            "bin_left": left,
            "bin_right": right,
            "bin_label": bin_label(left, right),
            "n_pairs": len(members),
            "n_conformers": len(members),
            "n_molecules": len({int(pair["molecule_id"]) for pair in members}),
            "mean_abs_rmsd_diff": float(np.mean([pair["abs_rmsd_diff"] for pair in members])),
            "mean_rmsd": float(np.mean([pair["mean_rmsd"] for pair in members])),
            "small_sample": len(members) < min_samples,
            "overflow": False,
        }
        for model_name, prefix in (("baseline", "baseline_"), ("seal3ds", "seal_")):
            for key in STRUCTURAL_KEYS:
                mean, ci, count = _mean_ci(
                    np.asarray([pair[f"{prefix}{key}"] for pair in members], dtype=np.float64),
                    z_value,
                )
                record[f"{model_name}_{key}"] = mean
                record[f"{model_name}_{key}_ci"] = ci
                record[f"{model_name}_{key}_n"] = count
        rows.append(record)
    return rows


def sample_count_rows(
    global_rows: Sequence[dict],
    matched_rows: Sequence[dict],
    edges: Sequence[Tuple[float, float]],
    min_samples: int,
) -> List[dict]:
    """Counts for every configured bin, including empty ones."""
    rows = []
    for analysis, model_name, source, count_key in (
        ("global", "baseline", [row for row in global_rows if row["model"] == "baseline"], "n_conformers"),
        ("global", "seal3ds", [row for row in global_rows if row["model"] == "seal3ds"], "n_conformers"),
        ("same_sample", "pair", list(matched_rows), "n_pairs"),
    ):
        lookup = {int(row["bin_index"]): row for row in source if int(row.get("bin_index", -1)) >= 0}
        for index, (left, right) in enumerate(edges):
            found = lookup.get(index)
            count = int(found[count_key]) if found else 0
            molecules = int(found["n_molecules"]) if found else 0
            rows.append(
                {
                    "analysis": analysis,
                    "model": model_name,
                    "bin_index": index,
                    "bin_left": left,
                    "bin_right": right,
                    "bin_label": bin_label(left, right),
                    "n": count,
                    "n_molecules": molecules,
                    "small_sample": count < min_samples,
                    "empty": count == 0,
                }
            )
    return rows
