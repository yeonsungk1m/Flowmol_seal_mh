"""Map Torsional Diffusion conformers onto each conditioned graph.

The processed graph and the RDKit conformer do not share an atom order.
``align_conformers`` places every GT coordinate into the graph's atom order so
RMSD, bond lengths, angles, and torsions use the same indices as sampling.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Dict, Sequence, Tuple

import numpy as np
import torch

from common import (
    REPO,
    apply_molecule_limit,
    assert_expected_counts,
    gold_cache_path,
    resolve,
    runnable_rows,
)
from geom_dataset import load_selected_molecules




def _as_list(value) -> list:
    if isinstance(value, (list, tuple)):
        return list(value)
    return [value]


def conformer_arrays(value) -> Tuple[object, np.ndarray]:
    """Return one template mol and coordinates [n_conf, n_atoms, 3]."""
    molecules = _as_list(value)
    template = None
    template_numbers = None
    positions = []
    for molecule in molecules:
        numbers = [atom.GetAtomicNum() for atom in molecule.GetAtoms()]
        if template is None:
            template = molecule
            template_numbers = numbers
        elif numbers != template_numbers:
            raise RuntimeError("Conformers of one SMILES do not share an atom order")
        if molecule.GetNumConformers() == 0:
            continue
        for conformer in molecule.GetConformers():
            coords = np.zeros((molecule.GetNumAtoms(), 3), dtype=np.float64)
            for index in range(molecule.GetNumAtoms()):
                point = conformer.GetAtomPosition(index)
                coords[index] = (point.x, point.y, point.z)
            positions.append(coords)
    if template is None or not positions:
        raise RuntimeError("Torsional Diffusion entry has no conformer coordinates")
    return template, np.stack(positions, axis=0)


def _smiles_keys(text: str) -> list:
    from rdkit import Chem

    found = []
    if text:
        found.append(text)
        molecule = Chem.MolFromSmiles(text)
        if molecule is not None:
            found.append(Chem.MolToSmiles(molecule, canonical=True))
            found.append(Chem.MolToSmiles(molecule, canonical=True, isomericSmiles=False))
    unique = []
    for key in found:
        if key not in unique:
            unique.append(key)
    return unique


def index_torsion_mols(raw: dict) -> Dict[str, tuple]:
    if not isinstance(raw, dict):
        raise RuntimeError("test_mols.pkl must be a dict of SMILES to RDKit conformers")
    index = {}
    for key, value in raw.items():
        for variant in _smiles_keys(str(key)):
            index.setdefault(variant, (str(key), value))
    return index


def lookup_torsion(index: Dict[str, tuple], smiles: str, corrected: str):
    for key in _smiles_keys(corrected) + _smiles_keys(smiles):
        if key in index:
            stored_key, value = index[key]
            return stored_key, value
    raise KeyError(corrected or smiles)


def _graph_mol(symbols, charges, bond_idxs, bond_types):
    from rdkit import Chem

    from structural_metrics import build_rdkit_mol

    graph = build_rdkit_mol(
        symbols,
        np.asarray(charges),
        np.asarray(bond_idxs),
        np.asarray(bond_types),
        np.zeros((len(symbols), 3), dtype=np.float64),
    )
    return Chem.Mol(graph)


def _prepare_reference(reference, mode: str):
    from rdkit import Chem

    prepared = Chem.Mol(reference)
    if mode == "aromatic":
        try:
            Chem.SanitizeMol(prepared)
            Chem.SetAromaticity(prepared)
        except Exception:
            pass
        return prepared
    try:
        Chem.Kekulize(prepared, clearAromaticFlags=True)
    except Exception:
        pass
    return prepared


def _match_atoms(graph, reference) -> Tuple[int, ...]:
    from rdkit import Chem

    if graph.GetNumAtoms() != reference.GetNumAtoms():
        raise RuntimeError(
            f"Atom count differs: graph {graph.GetNumAtoms()} vs torsional mol {reference.GetNumAtoms()}"
        )
    for mode in ("exact", "aromatic", "connectivity"):
        prepared = _prepare_reference(reference, mode)
        query = Chem.Mol(graph)
        for atom in query.GetAtoms():
            atom.SetNoImplicit(True)
            atom.SetIsAromatic(False)
        for bond in query.GetBonds():
            bond.SetIsAromatic(False)
            if mode == "connectivity":
                bond.SetBondType(Chem.BondType.UNSPECIFIED)
            elif mode == "aromatic" and bond.GetBondType() in (
                Chem.BondType.SINGLE,
                Chem.BondType.DOUBLE,
                Chem.BondType.AROMATIC,
            ):
                begin = bond.GetBeginAtom().GetAtomicNum()
                end = bond.GetEndAtom().GetAtomicNum()
                if begin > 1 and end > 1 and _in_ring(graph, bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()):
                    bond.SetBondType(Chem.BondType.AROMATIC)
        matches = prepared.GetSubstructMatches(query, uniquify=True, useChirality=False)
        for match in matches:
            if _mapping_ok(graph, prepared, match, allow_kekule=mode != "exact"):
                return tuple(int(index) for index in match)
    raise RuntimeError("No atom mapping preserves element, charge, and bond correspondence")


def _in_ring(molecule, begin: int, end: int) -> bool:
    bond = molecule.GetBondBetweenAtoms(int(begin), int(end))
    return bool(bond is not None and bond.IsInRing())


def _mapping_ok(graph, reference, match, allow_kekule: bool) -> bool:
    from rdkit import Chem

    flexible = {Chem.BondType.SINGLE, Chem.BondType.DOUBLE, Chem.BondType.AROMATIC}
    for index, atom in enumerate(graph.GetAtoms()):
        other = reference.GetAtomWithIdx(int(match[index]))
        if atom.GetAtomicNum() != other.GetAtomicNum():
            return False
        if int(atom.GetFormalCharge()) != int(other.GetFormalCharge()):
            return False
    for bond in graph.GetBonds():
        left = int(match[bond.GetBeginAtomIdx()])
        right = int(match[bond.GetEndAtomIdx()])
        other = reference.GetBondBetweenAtoms(left, right)
        if other is None:
            return False
        if bond.GetBondType() == other.GetBondType():
            continue
        if not allow_kekule:
            return False
        if bond.GetBondType() not in flexible or other.GetBondType() not in flexible:
            return False
        if not (bond.IsInRing() and other.IsInRing()):
            return False
    return True


def align_conformers(symbols, charges, bond_idxs, bond_types, reference) -> Tuple[np.ndarray, np.ndarray]:
    """Return graph-ordered coordinates [n_conf, n_atoms, 3] and the source atom index."""
    template, coords = conformer_arrays(reference)
    graph = _graph_mol(symbols, charges, bond_idxs, bond_types)
    mapping = _match_atoms(graph, template)
    source = np.asarray(mapping, dtype=np.int64)
    ordered = coords[:, source, :]
    if ordered.shape[1] != len(symbols):
        raise RuntimeError("Aligned coordinates do not match the graph width")
    return ordered, source


def _records_by_id(config: dict):
    limited = apply_molecule_limit(config)
    records = load_selected_molecules(limited, REPO)
    rows = runnable_rows(resolve(limited["selection"]["molecule_list"]))
    if len(records) != len(rows):
        raise RuntimeError(f"Loaded {len(records)} graphs for {len(rows)} list rows")
    return records, rows


def build_torsion_gold(config: dict, torsion_path: Path) -> dict:
    import pickle

    from rdkit import RDLogger

    RDLogger.DisableLog("rdApp.*")
    records, rows = _records_by_id(config)
    if not config["selection"].get("limit"):
        assert_expected_counts(rows, config["dataset"].get("expect_counts"))
    with Path(torsion_path).open("rb") as handle:
        raw = pickle.load(handle)
    index = index_torsion_mols(raw)
    molecules = []
    for record, row in zip(records, rows):
        smiles = row["smiles"]
        corrected = row.get("corrected_smiles") or smiles
        try:
            stored_key, value = lookup_torsion(index, smiles, corrected)
        except KeyError as exc:
            raise RuntimeError(f"No Torsional Diffusion conformer for {corrected}") from exc
        positions, source = align_conformers(
            record["symbols"],
            record["charges"],
            record["bond_idxs"],
            record["bond_types"],
            value,
        )
        expected = int(row["torsion_n_conformers"])
        if int(positions.shape[0]) != expected:
            raise RuntimeError(
                f"{corrected} has {positions.shape[0]} torsional conformers, CSV lists {expected}"
            )
        molecules.append(
            {
                "molecule_id": int(record["molecule_id"]),
                "split": row["split"],
                "group_index": int(row["group_index"]),
                "smiles": smiles,
                "corrected_smiles": corrected,
                "torsion_key": stored_key,
                "symbols": list(record["symbols"]),
                "atom_index": record["atom_index"].long().cpu(),
                "charges": record["charges"].long().cpu(),
                "bond_idxs": record["bond_idxs"].long().cpu(),
                "bond_types": record["bond_types"].long().cpu(),
                "positions": torch.tensor(positions, dtype=torch.float32),
                "source_atom_index": torch.tensor(source, dtype=torch.long),
                "n_gold": int(positions.shape[0]),
                "n_generated": int(row["n_generated_if_2x"]),
            }
        )
    payload = _payload(molecules, "torsional_diffusion_test_mols", str(Path(torsion_path).resolve()))
    if not config["selection"].get("limit"):
        _assert_payload_counts(payload, config["dataset"].get("expect_counts"))
    return payload


def processed_gold(config: dict) -> dict:
    """MiDi coordinates stored on the processed graphs. This is not the 19,629 set."""
    records, rows = _records_by_id(config)
    molecules = []
    for record, row in zip(records, rows):
        positions = record["positions"].float().cpu()
        molecules.append(
            {
                "molecule_id": int(record["molecule_id"]),
                "split": row["split"],
                "group_index": int(row["group_index"]),
                "smiles": row["smiles"],
                "corrected_smiles": row.get("corrected_smiles") or row["smiles"],
                "torsion_key": "",
                "symbols": list(record["symbols"]),
                "atom_index": record["atom_index"].long().cpu(),
                "charges": record["charges"].long().cpu(),
                "bond_idxs": record["bond_idxs"].long().cpu(),
                "bond_types": record["bond_types"].long().cpu(),
                "positions": positions,
                "source_atom_index": torch.arange(positions.shape[1], dtype=torch.long),
                "n_gold": int(positions.shape[0]),
                "n_generated": int(row["n_generated_if_2x"]),
            }
        )
    return _payload(molecules, "processed_midi_conformers", "")


def _payload(molecules: Sequence[dict], source: str, torsion_path: str) -> dict:
    n_conformers = int(sum(int(molecule["n_gold"]) for molecule in molecules))
    return {
        "source": source,
        "torsion_mols": torsion_path,
        "n_molecules": len(molecules),
        "n_conformers": n_conformers,
        "n_val": sum(molecule["split"] == "val" for molecule in molecules),
        "n_test": sum(molecule["split"] == "test" for molecule in molecules),
        "molecules": list(molecules),
    }


def _assert_payload_counts(payload: dict, expected: dict = None) -> None:
    expected = expected or {"val": 97, "test": 91, "conformers": 19629}
    found = {
        "val": int(payload["n_val"]),
        "test": int(payload["n_test"]),
        "conformers": int(payload["n_conformers"]),
    }
    wanted = {key: int(expected[key]) for key in found}
    if found != wanted:
        raise RuntimeError(f"Gold cache counts {found} do not match {wanted}")


def save_gold(path: Path, payload: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)
    write_index(path.with_name("index.csv"), payload)


def write_index(path: Path, payload: dict) -> None:
    fields = [
        "molecule_id",
        "split",
        "group_index",
        "smiles",
        "corrected_smiles",
        "torsion_key",
        "n_atoms",
        "n_gold",
        "n_generated",
    ]
    rows = []
    for molecule in payload["molecules"]:
        rows.append(
            {
                "molecule_id": molecule["molecule_id"],
                "split": molecule["split"],
                "group_index": molecule["group_index"],
                "smiles": molecule["smiles"],
                "corrected_smiles": molecule["corrected_smiles"],
                "torsion_key": molecule["torsion_key"],
                "n_atoms": len(molecule["symbols"]),
                "n_gold": molecule["n_gold"],
                "n_generated": molecule["n_generated"],
            }
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def load_gold(path: Path) -> dict:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if "molecules" not in payload:
        raise RuntimeError(f"{path} is not a conditional gold cache")
    return payload


def gold_by_id(payload: dict) -> dict:
    return {int(molecule["molecule_id"]): molecule for molecule in payload["molecules"]}


def resolve_gold(config: dict) -> dict:
    source = str(config["dataset"].get("gold_source", "torsion"))
    if source == "processed":
        return processed_gold(config)
    if source != "torsion":
        raise ValueError(f"gold_source must be torsion or processed, got {source!r}")
    path = gold_cache_path(config)
    if not path.is_file():
        raise FileNotFoundError(
            f"Torsional Diffusion gold cache is missing: {path}\n"
            "Build it once the GEOM-Drugs test_mols.pkl from Torsional Diffusion is available:\n"
            "  python evaluation/Evaluation_conditional/build_gold.py "
            "--config evaluation/Evaluation_conditional/config.yaml "
            "--torsion_mols /path/to/test_mols.pkl\n"
            "That file is a SMILES-to-conformer dict. The 19,629 coordinates are not in this repository."
        )
    payload = load_gold(path)
    if payload.get("source") != "torsional_diffusion_test_mols":
        raise RuntimeError(f"{path} source is {payload.get('source')!r}, expected torsional diffusion GT")
    limited = apply_molecule_limit(config)
    rows = runnable_rows(resolve(limited["selection"]["molecule_list"]))
    wanted = set(range(len(rows)))
    found = set(gold_by_id(payload))
    missing = sorted(wanted - found)
    if missing:
        raise RuntimeError(f"Gold cache is missing molecule ids {missing[:8]}")
    if not config["selection"].get("limit"):
        _assert_payload_counts(payload, config["dataset"].get("expect_counts"))
    return payload
