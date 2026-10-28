"""Coverage, AMR, and gold-referenced structural errors.

RMSD definition
--------------
Primary RMSD is heavy-atom RMSD in Angstrom:

    RMSD(x, y) = sqrt( (1/H) sum_{i=1..H} ||R x_i + t - y_{pi(i)}||^2 )

H is the number of non-hydrogen atoms. ``R`` is a proper rotation (determinant
+1) and ``t`` is a translation. ``pi`` is the identity for ``rmsd_mode=kabsch``
and the minimum over RDKit graph automorphisms of the heavy-atom molecule for
``rmsd_mode=symmetry`` (``GetBestRMS``, at most ``max_symmetry_matches`` maps).
Hydrogens are removed before the symmetry match, so the automorphism group is
that of the heavy-atom graph. If symmetry matching fails for a pair, that pair
uses the fixed-order Kabsch RMSD and is counted as a fallback.

Coverage uses ``<= threshold``. Recall is over the gold ensemble and precision
is over the generated ensemble. Reported COV/AMR values are unweighted means
of the per-molecule scores.

Bond, angle, and torsion errors are computed in the original atom order against
the gold conformer with the smallest primary RMSD. That choice is RMSD-based.
Clash rate does not use gold coordinates.
"""

from __future__ import annotations

from typing import Dict, List, Sequence

import numpy as np

from structural_metrics import build_geometry_index, geometry_errors, mmff_strain

RMSD_DEFINITION = (
    "Heavy-atom RMSD (Angstrom) after rigid alignment. "
    "symmetry mode: RDKit GetBestRMS on the molecule with hydrogens removed, "
    "proper atom automorphisms, capped by max_symmetry_matches. "
    "kabsch mode: fixed atom order, Kabsch rotation with det +1. "
    "RMSD = sqrt(mean_i ||x_i - y_i||^2). "
    "Coverage counts pairs with RMSD <= threshold. "
    "Structural errors use the original atom order and the gold conformer "
    "with the smallest primary RMSD."
)


def kabsch_rotation(mobile: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Proper rotation that maps centered ``mobile`` onto centered ``target``."""
    covariance = mobile.T @ target
    u_mat, _, vh_mat = np.linalg.svd(covariance)
    v_mat = vh_mat.T
    rotation = v_mat @ u_mat.T
    if np.linalg.det(rotation) < 0:
        v_mat = v_mat.copy()
        v_mat[:, -1] *= -1
        rotation = v_mat @ u_mat.T
    return rotation


def kabsch_rmsd(mobile: np.ndarray, target: np.ndarray) -> float:
    """Fixed-order heavy-or-all atom RMSD. Both inputs are [N, 3] in the same order."""
    mobile = np.asarray(mobile, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    if mobile.shape != target.shape or mobile.ndim != 2 or mobile.shape[1] != 3:
        raise ValueError(f"RMSD inputs must be [N, 3] and equal, got {mobile.shape} vs {target.shape}")
    if mobile.shape[0] == 0:
        return float("nan")
    if mobile.shape[0] == 1:
        return 0.0
    mobile_c = mobile - mobile.mean(axis=0, keepdims=True)
    target_c = target - target.mean(axis=0, keepdims=True)
    rotation = kabsch_rotation(mobile_c, target_c)
    aligned = mobile_c @ rotation.T
    return float(np.sqrt(np.mean(np.sum((aligned - target_c) ** 2, axis=-1))))


def kabsch_rmsd_matrix(generated: np.ndarray, gold: np.ndarray, heavy_index: np.ndarray) -> np.ndarray:
    """[M, R] fixed-order Kabsch RMSD. ``generated`` is [M, N, 3], ``gold`` is [R, N, 3]."""
    gen = np.asarray(generated, dtype=np.float64)[:, heavy_index, :]
    ref = np.asarray(gold, dtype=np.float64)[:, heavy_index, :]
    n_gen, n_atoms, _ = gen.shape
    n_ref = ref.shape[0]
    out = np.empty((n_gen, n_ref), dtype=np.float64)
    for i in range(n_gen):
        for j in range(n_ref):
            out[i, j] = kabsch_rmsd(gen[i], ref[j])
    return out


def _heavy_mol(mol):
    from rdkit import Chem

    heavy = Chem.RemoveHs(mol, sanitize=False)
    if heavy.GetNumAtoms() == 0:
        return None
    return heavy


def symmetry_rmsd_matrix(
    generated: np.ndarray,
    gold: np.ndarray,
    symbols: Sequence[str],
    charges: np.ndarray,
    bond_idxs: np.ndarray,
    bond_types: np.ndarray,
    heavy_index: np.ndarray,
    max_matches: int,
) -> tuple:
    """[M, R] symmetry-aware heavy-atom RMSD and the number of Kabsch fallbacks."""
    from rdkit.Chem.rdMolAlign import GetBestRMS

    from structural_metrics import build_rdkit_mol

    fallback = kabsch_rmsd_matrix(generated, gold, heavy_index)
    n_gen = generated.shape[0]
    n_ref = gold.shape[0]
    out = np.empty_like(fallback)
    used_fallback = np.zeros((n_gen, n_ref), dtype=bool)
    n_fallback = 0
    gold_mols = []
    for ref_index in range(n_ref):
        mol = _heavy_mol(build_rdkit_mol(symbols, charges, bond_idxs, bond_types, gold[ref_index]))
        gold_mols.append(mol)
    for gen_index in range(n_gen):
        probe = _heavy_mol(
            build_rdkit_mol(symbols, charges, bond_idxs, bond_types, generated[gen_index])
        )
        for ref_index, reference in enumerate(gold_mols):
            if probe is None or reference is None or probe.GetNumAtoms() != reference.GetNumAtoms():
                out[gen_index, ref_index] = fallback[gen_index, ref_index]
                used_fallback[gen_index, ref_index] = True
                n_fallback += 1
                continue
            try:
                out[gen_index, ref_index] = float(
                    GetBestRMS(probe, reference, maxMatches=int(max_matches))
                )
            except Exception:
                out[gen_index, ref_index] = fallback[gen_index, ref_index]
                used_fallback[gen_index, ref_index] = True
                n_fallback += 1
    return out, n_fallback, used_fallback


def coverage_and_amr(rmsd: np.ndarray, threshold: float) -> Dict[str, float]:
    """``rmsd`` has shape [n_generated, n_gold]."""
    rmsd = np.asarray(rmsd, dtype=np.float64)
    if rmsd.ndim != 2 or rmsd.size == 0:
        raise ValueError("RMSD matrix must have shape [n_generated, n_gold]")
    min_over_generated = rmsd.min(axis=0)
    min_over_gold = rmsd.min(axis=1)
    limit = float(threshold)
    return {
        "cov_r": float(np.mean(min_over_generated <= limit)),
        "cov_p": float(np.mean(min_over_gold <= limit)),
        "amr_r": float(np.mean(min_over_generated)),
        "amr_p": float(np.mean(min_over_gold)),
        "n_generated": int(rmsd.shape[0]),
        "n_gold": int(rmsd.shape[1]),
    }


def heavy_indices(symbols: Sequence[str]) -> np.ndarray:
    return np.asarray([i for i, symbol in enumerate(symbols) if symbol != "H"], dtype=np.int64)


def evaluate_molecules(
    generated_molecules: Sequence[dict],
    gold_by_id: Dict[int, dict],
    metrics_cfg: dict,
) -> Dict[str, list]:
    """Per-conformer rows and per-molecule COV/AMR rows."""
    threshold = float(metrics_cfg["rmsd_threshold"])
    mode = str(metrics_cfg["rmsd_mode"])
    heavy_only = bool(metrics_cfg.get("heavy_atoms_only", True))
    clash_scale = float(metrics_cfg["clash_scale"])
    clash_distance = int(metrics_cfg["clash_min_graph_distance"])
    max_matches = int(metrics_cfg.get("max_symmetry_matches", 10000))
    compute_strain = bool(metrics_cfg.get("compute_strain", False))
    strain_iters = int(metrics_cfg.get("strain_max_iters", 200))

    conformer_rows = []
    molecule_rows = []
    n_fallback = 0
    n_pairs = 0
    for generated in generated_molecules:
        molecule_id = int(generated["molecule_id"])
        gold = gold_by_id[molecule_id]
        symbols = list(generated["symbols"])
        if list(gold["symbols"]) != symbols:
            raise RuntimeError(f"Atom symbols differ for molecule {molecule_id}")
        if not np.array_equal(generated["atom_index"], gold["atom_index"]):
            raise RuntimeError(f"Atom ordering differs for molecule {molecule_id}")
        if not np.array_equal(generated["bond_idxs"], gold["bond_idxs"]) or not np.array_equal(
            generated["bond_types"], gold["bond_types"]
        ):
            raise RuntimeError(f"Bonds differ for molecule {molecule_id}")
        gen_pos = np.asarray(generated["positions"], dtype=np.float64)
        gold_pos = np.asarray(gold["positions"], dtype=np.float64)
        if gen_pos.shape[1:] != gold_pos.shape[1:]:
            raise RuntimeError(
                f"Coordinate shape mismatch for molecule {molecule_id}: {gen_pos.shape} vs {gold_pos.shape}"
            )
        for conformer in gen_pos:
            for reference in gold_pos:
                if np.allclose(conformer, reference, atol=1e-6):
                    raise RuntimeError(
                        f"Generated coordinates for molecule {molecule_id} copy a gold conformer. "
                        "Gold coordinates must not enter sampling."
                    )
        atom_index = heavy_indices(symbols) if heavy_only else np.arange(len(symbols))
        if atom_index.size == 0:
            raise RuntimeError(f"Molecule {molecule_id} has no atoms for RMSD")
        kabsch = kabsch_rmsd_matrix(gen_pos, gold_pos, atom_index)
        fallback_matrix = None
        if mode == "kabsch":
            primary = kabsch
        elif mode == "symmetry":
            primary, fallback, fallback_matrix = symmetry_rmsd_matrix(
                gen_pos,
                gold_pos,
                symbols,
                np.asarray(generated["charges"]),
                np.asarray(generated["bond_idxs"]),
                np.asarray(generated["bond_types"]),
                atom_index,
                max_matches,
            )
            n_fallback += fallback
            n_pairs += int(primary.size)
        else:
            raise ValueError(f"rmsd_mode must be symmetry or kabsch, got {mode!r}")
        scores = coverage_and_amr(primary, threshold)
        scores["molecule_id"] = molecule_id
        scores["n_atoms"] = int(len(symbols))
        scores["n_heavy"] = int(heavy_indices(symbols).size)
        molecule_rows.append(scores)

        geometry = build_geometry_index(
            len(symbols),
            np.asarray(generated["bond_idxs"]),
            np.asarray(generated["bond_types"]),
            symbols,
            clash_min_distance=clash_distance,
        )
        nearest = primary.argmin(axis=1)
        for conformer_id in range(gen_pos.shape[0]):
            gold_index = int(nearest[conformer_id])
            errors = geometry_errors(gen_pos[conformer_id], gold_pos[gold_index], geometry, clash_scale)
            energy = np.nan
            strain = np.nan
            if compute_strain:
                energy, strain = mmff_strain(
                    symbols,
                    generated["charges"],
                    generated["bond_idxs"],
                    generated["bond_types"],
                    gen_pos[conformer_id],
                    strain_iters,
                )
            conformer_rows.append(
                {
                    "molecule_id": molecule_id,
                    "conformer_id": conformer_id,
                    "n_atoms": int(len(symbols)),
                    "n_heavy": int(atom_index.size),
                    "n_gold": int(gold_pos.shape[0]),
                    "min_rmsd": float(primary[conformer_id].min()),
                    "nearest_gold_index": gold_index,
                    "kabsch_min_rmsd": float(kabsch[conformer_id].min()),
                    "symmetry_fallback_pairs": int(fallback_matrix[conformer_id].sum())
                    if fallback_matrix is not None
                    else 0,
                    **errors,
                    "mmff_energy": energy,
                    "mmff_strain": strain,
                }
            )
    return {
        "conformers": conformer_rows,
        "molecules": molecule_rows,
        "n_symmetry_fallbacks": n_fallback,
        "n_rmsd_pairs": n_pairs if mode == "symmetry" else int(sum(r["n_generated"] * r["n_gold"] for r in molecule_rows)),
    }


def mean_metric(rows: Sequence[dict], key: str) -> float:
    values = np.asarray([row[key] for row in rows], dtype=np.float64)
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return float("nan")
    return float(finite.mean())


def comparison_row(model_name: str, evaluation: dict, threshold: float, rmsd_mode: str) -> dict:
    molecules = evaluation["molecules"]
    conformers = evaluation["conformers"]
    return {
        "model": model_name,
        "n_molecules": len(molecules),
        "n_conformers": len(conformers),
        "rmsd_threshold": threshold,
        "rmsd_mode": rmsd_mode,
        "cov_r": mean_metric(molecules, "cov_r"),
        "cov_p": mean_metric(molecules, "cov_p"),
        "amr_r": mean_metric(molecules, "amr_r"),
        "amr_p": mean_metric(molecules, "amr_p"),
        "cov_r_median": _median(molecules, "cov_r"),
        "cov_p_median": _median(molecules, "cov_p"),
        "amr_r_median": _median(molecules, "amr_r"),
        "amr_p_median": _median(molecules, "amr_p"),
        "bond_length_mae": mean_metric(conformers, "bond_length_mae"),
        "bond_angle_mae": mean_metric(conformers, "bond_angle_mae"),
        "torsion_error": mean_metric(conformers, "torsion_error"),
        "steric_clash_rate": mean_metric(conformers, "steric_clash_rate"),
        "mmff_energy": mean_metric(conformers, "mmff_energy"),
        "mmff_strain": mean_metric(conformers, "mmff_strain"),
        "n_symmetry_fallbacks": evaluation["n_symmetry_fallbacks"],
        "n_rmsd_pairs": evaluation["n_rmsd_pairs"],
    }


def _median(rows: Sequence[dict], key: str) -> float:
    values = np.asarray([row[key] for row in rows], dtype=np.float64)
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return float("nan")
    return float(np.median(finite))
