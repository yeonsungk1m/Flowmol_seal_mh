"""Bond, angle, torsion, clash, and optional MMFF strain.

Gold-based errors use the same atom indices as the conditioned graph.
They are invariant to global rotation, so they do not depend on the RMSD
alignment. Nearest-gold selection is done by the caller from RMSD.
"""

from __future__ import annotations

from typing import Dict, Sequence, Tuple

import numpy as np

# Bondi van der Waals radii, Angstrom.
VDW_RADII = {
    "H": 1.20,
    "C": 1.70,
    "N": 1.55,
    "O": 1.52,
    "F": 1.47,
    "P": 1.80,
    "S": 1.80,
    "Cl": 1.75,
    "Br": 1.85,
    "I": 1.98,
}


def circular_abs_delta(degrees: np.ndarray) -> np.ndarray:
    """Smallest absolute difference on a circle, in [0, 180]."""
    delta = (np.asarray(degrees, dtype=np.float64) + 180.0) % 360.0 - 180.0
    return np.abs(delta)


def build_geometry_index(
    n_atoms: int,
    bond_idxs: np.ndarray,
    bond_types: np.ndarray,
    symbols: Sequence[str],
    clash_min_distance: int = 4,
) -> Dict[str, np.ndarray]:
    """Bond pairs, angle triplets, proper torsions, and clash candidate pairs.

    A clash candidate is an atom pair whose bond-graph distance is at least
    ``clash_min_distance`` (default 4, so 1-2, 1-3, and 1-4 pairs are excluded).
    Pairs in different components are included.
    """
    neighbors = [[] for _ in range(n_atoms)]
    bonds = []
    seen = set()
    for raw, bond_type in zip(np.asarray(bond_idxs), np.asarray(bond_types)):
        order = int(bond_type)
        if order <= 0:
            continue
        a, b = int(raw[0]), int(raw[1])
        if a == b or not (0 <= a < n_atoms and 0 <= b < n_atoms):
            continue
        key = (a, b) if a < b else (b, a)
        if key in seen:
            continue
        seen.add(key)
        bonds.append(key)
        neighbors[a].append(b)
        neighbors[b].append(a)

    angles = []
    for center, neigh in enumerate(neighbors):
        unique = sorted(set(neigh))
        for left in range(len(unique)):
            for right in range(left + 1, len(unique)):
                angles.append((unique[left], center, unique[right]))

    torsions = []
    for left_atom, right_atom in bonds:
        for outer_left in sorted(set(neighbors[left_atom])):
            if outer_left == right_atom:
                continue
            for outer_right in sorted(set(neighbors[right_atom])):
                if outer_right == left_atom or outer_right == outer_left:
                    continue
                torsions.append((outer_left, left_atom, right_atom, outer_right))

    distance = np.full((n_atoms, n_atoms), -1, dtype=np.int16)
    for source in range(n_atoms):
        distance[source, source] = 0
        queue = [source]
        while queue:
            current = queue.pop(0)
            for nxt in neighbors[current]:
                if distance[source, nxt] < 0:
                    distance[source, nxt] = distance[source, current] + 1
                    queue.append(nxt)
    clash_pairs = []
    for i in range(n_atoms):
        for j in range(i + 1, n_atoms):
            hop = int(distance[i, j])
            if hop < 0 or hop >= int(clash_min_distance):
                clash_pairs.append((i, j))

    radii = np.asarray([VDW_RADII[symbol] for symbol in symbols], dtype=np.float64)
    return {
        "bonds": np.asarray(bonds, dtype=np.int64).reshape(-1, 2),
        "angles": np.asarray(angles, dtype=np.int64).reshape(-1, 3),
        "torsions": np.asarray(torsions, dtype=np.int64).reshape(-1, 4),
        "clash_pairs": np.asarray(clash_pairs, dtype=np.int64).reshape(-1, 2),
        "radii": radii,
    }


def _bond_lengths(positions: np.ndarray, bonds: np.ndarray) -> np.ndarray:
    delta = positions[bonds[:, 0]] - positions[bonds[:, 1]]
    return np.linalg.norm(delta, axis=-1)


def _bond_angles(positions: np.ndarray, angles: np.ndarray) -> np.ndarray:
    left = positions[angles[:, 0]] - positions[angles[:, 1]]
    right = positions[angles[:, 2]] - positions[angles[:, 1]]
    denom = np.linalg.norm(left, axis=-1) * np.linalg.norm(right, axis=-1)
    cosine = np.sum(left * right, axis=-1) / np.clip(denom, 1e-8, None)
    return np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0)))


def _dihedrals(positions: np.ndarray, torsions: np.ndarray) -> np.ndarray:
    p0 = positions[torsions[:, 0]]
    p1 = positions[torsions[:, 1]]
    p2 = positions[torsions[:, 2]]
    p3 = positions[torsions[:, 3]]
    bond_left = p0 - p1
    bond_mid = p2 - p1
    bond_right = p3 - p2
    mid_norm = np.clip(np.linalg.norm(bond_mid, axis=-1, keepdims=True), 1e-8, None)
    mid_unit = bond_mid / mid_norm
    v_vec = bond_left - np.sum(bond_left * mid_unit, axis=-1, keepdims=True) * mid_unit
    w_vec = bond_right - np.sum(bond_right * mid_unit, axis=-1, keepdims=True) * mid_unit
    x_comp = np.sum(v_vec * w_vec, axis=-1)
    y_comp = np.sum(np.cross(mid_unit, v_vec) * w_vec, axis=-1)
    return np.degrees(np.arctan2(y_comp, x_comp))


def steric_clash_rate(
    positions: np.ndarray,
    clash_pairs: np.ndarray,
    radii: np.ndarray,
    scale: float,
) -> Tuple[float, int, int]:
    """Fraction of eligible non-bonded pairs closer than ``scale * (r_i + r_j)``."""
    n_pairs = int(clash_pairs.shape[0])
    if n_pairs == 0:
        return 0.0, 0, 0
    distance = np.linalg.norm(positions[clash_pairs[:, 0]] - positions[clash_pairs[:, 1]], axis=-1)
    limit = float(scale) * (radii[clash_pairs[:, 0]] + radii[clash_pairs[:, 1]])
    n_clash = int(np.sum(distance < limit))
    return n_clash / n_pairs, n_clash, n_pairs


def geometry_errors(
    generated: np.ndarray,
    gold: np.ndarray,
    index: Dict[str, np.ndarray],
    clash_scale: float,
) -> Dict[str, float]:
    """Errors of one generated conformer against one gold conformer."""
    generated = np.asarray(generated, dtype=np.float64)
    gold = np.asarray(gold, dtype=np.float64)
    bonds = index["bonds"]
    angles = index["angles"]
    torsions = index["torsions"]
    if bonds.shape[0] == 0:
        bond_mae = np.nan
    else:
        bond_mae = float(np.mean(np.abs(_bond_lengths(generated, bonds) - _bond_lengths(gold, bonds))))
    if angles.shape[0] == 0:
        angle_mae = np.nan
    else:
        angle_mae = float(np.mean(np.abs(_bond_angles(generated, angles) - _bond_angles(gold, angles))))
    if torsions.shape[0] == 0:
        torsion = np.nan
    else:
        torsion = float(np.mean(circular_abs_delta(_dihedrals(generated, torsions) - _dihedrals(gold, torsions))))
    clash_rate, n_clash, n_eligible = steric_clash_rate(
        generated, index["clash_pairs"], index["radii"], clash_scale
    )
    return {
        "bond_length_mae": bond_mae,
        "bond_angle_mae": angle_mae,
        "torsion_error": torsion,
        "steric_clash_rate": float(clash_rate),
        "n_clash_pairs": n_clash,
        "n_eligible_pairs": n_eligible,
    }


_BOND_ORDER = None


def build_rdkit_mol(symbols, charges, bond_idxs, bond_types, positions):
    """Explicit-hydrogen RDKit molecule. Implicit hydrogens are disabled."""
    from rdkit import Chem

    global _BOND_ORDER
    if _BOND_ORDER is None:
        _BOND_ORDER = {
            1: Chem.BondType.SINGLE,
            2: Chem.BondType.DOUBLE,
            3: Chem.BondType.TRIPLE,
            4: Chem.BondType.AROMATIC,
        }
    molecule = Chem.RWMol()
    for symbol, charge in zip(symbols, charges):
        atom = Chem.Atom(str(symbol))
        atom.SetFormalCharge(int(charge))
        atom.SetNoImplicit(True)
        molecule.AddAtom(atom)
    for raw, bond_type in zip(np.asarray(bond_idxs), np.asarray(bond_types)):
        order = _BOND_ORDER.get(int(bond_type))
        if order is None:
            continue
        begin, end = int(raw[0]), int(raw[1])
        if molecule.GetBondBetweenAtoms(begin, end) is None:
            molecule.AddBond(begin, end, order)
    mol = molecule.GetMol()
    conformer = Chem.Conformer(mol.GetNumAtoms())
    coords = np.asarray(positions, dtype=np.float64)
    for index in range(coords.shape[0]):
        conformer.SetAtomPosition(index, coords[index].tolist())
    mol.AddConformer(conformer, assignId=True)
    return mol


def mmff_strain(symbols, charges, bond_idxs, bond_types, positions, max_iters: int) -> Tuple[float, float]:
    """Single-point MMFF94 energy and strain versus a capped minimization.

    Strain is ``E(conformer) - E(minimized)`` in kcal/mol. Both values are NaN
    when RDKit cannot build an MMFF94 force field. The minimized geometry is
    discarded; coordinates passed in are not modified.
    """
    from rdkit import Chem
    from rdkit.Chem import AllChem

    mol = build_rdkit_mol(symbols, charges, bond_idxs, bond_types, positions)
    try:
        Chem.SanitizeMol(mol)
    except Exception:
        return np.nan, np.nan
    props = AllChem.MMFFGetMoleculeProperties(mol, mmffVariant="MMFF94")
    if props is None:
        return np.nan, np.nan
    force_field = AllChem.MMFFGetMoleculeForceField(mol, props)
    if force_field is None:
        return np.nan, np.nan
    energy = float(force_field.CalcEnergy())
    if max_iters <= 0:
        return energy, np.nan
    force_field.Minimize(maxIts=int(max_iters))
    minimized = float(force_field.CalcEnergy())
    return energy, energy - minimized
