"""GEOM-Drugs test molecules and the official split leakage check.

Conformers that share atom types, formal charges, bond indices, and bond types
are one conditioned graph. Grouping reuses ``topology_key`` from
``evaluation/posthoc/lossnet_ranking.py``. Gold coordinates are returned to the
evaluation stage only. ``graph_conditions`` drops them before sampling.
"""

from __future__ import annotations

import csv
import importlib.util
import pickle
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch

from conditional_sampling import GraphCondition, upper_bond_labels


REPO = Path(__file__).resolve().parents[2]


def _ranking():
    path = REPO / "evaluation" / "posthoc" / "lossnet_ranking.py"
    spec = importlib.util.spec_from_file_location("flowmol_lossnet_ranking", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _read_smiles(path: Path) -> set:
    with Path(path).open("rb") as handle:
        values = pickle.load(handle)
    if not isinstance(values, list):
        raise RuntimeError(f"{path} does not contain a SMILES list")
    return set(values)


def check_smiles_leakage(dataset_cfg: dict, repo: Path = REPO) -> dict:
    """Molecule-level overlap of the processed GEOM split SMILES lists.

    The processed coordinate file does not store a reliable conformer-to-SMILES
    map (the writer keeps one SMILES per raw molecule and does not drop failed
    conformers from that list). The split identity used here is the SMILES list
    written beside each split. An intersection aborts the evaluation.
    """
    def resolve(key):
        path = Path(dataset_cfg[key])
        return path if path.is_absolute() else repo / path

    train = _read_smiles(resolve("train_smiles"))
    val = _read_smiles(resolve("val_smiles"))
    test = _read_smiles(resolve("test_smiles"))
    report = {
        "n_train_smiles": len(train),
        "n_val_smiles": len(val),
        "n_test_smiles": len(test),
        "n_train_test_overlap": len(train & test),
        "n_val_test_overlap": len(val & test),
        "n_train_val_overlap": len(train & val),
        "check": "official processed-split SMILES identity",
        "graph_hash_against_train_coordinates": False,
        "graph_hash_note": (
            "Train coordinates are a separate multi-gigabyte tensor. "
            "This check does not hash every training conformer. "
            "It uses the molecule SMILES lists that define the split."
        ),
    }
    if report["n_train_test_overlap"] or report["n_val_test_overlap"]:
        raise RuntimeError(
            "Train/test molecule leakage in the GEOM SMILES split. "
            f"train∩test={report['n_train_test_overlap']}, val∩test={report['n_val_test_overlap']}. "
            "Evaluation stopped before sampling."
        )
    return report


def _resolve(path_value: str, repo: Path) -> Path:
    path = Path(path_value)
    return path if path.is_absolute() else repo / path


def _listed_groups(path: Path, default_split: str) -> List[dict]:
    with path.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    chosen = []
    seen = set()
    for row in rows:
        raw_index = str(row.get("group_index", "")).strip()
        if not raw_index:
            continue
        split = str(row.get("split") or default_split).strip()
        group_index = int(raw_index)
        key = (split, group_index)
        if key in seen:
            raise RuntimeError(f"Duplicate {split} group_index {group_index} in {path}")
        seen.add(key)
        chosen.append(
            {
                "split": split,
                "group_index": group_index,
                "n_generated": int(row["n_generated_if_2x"]),
            }
        )
    if not chosen:
        raise RuntimeError(f"No runnable group_index rows in {path}")
    return chosen


def _load_split(dataset_cfg: dict, repo: Path, split: str):
    data_path = _resolve(dataset_cfg["processed_data_dir"], repo) / f"{split}_data_processed.pt"
    if not data_path.is_file():
        raise FileNotFoundError(f"Processed split not found: {data_path}")
    cache = data_path.parent / f"{split}_topology_groups.pt"
    data = torch.load(data_path, map_location="cpu", weights_only=False)
    groups = _ranking().load_groups(data, cache, index_limit=None, rebuild=False)
    return data, groups


def load_selected_molecules(cfg: dict, repo: Path = REPO) -> List[dict]:
    dataset_cfg = cfg["dataset"]
    selection = cfg["selection"]
    ranking = _ranking()
    generate_for_id = {}
    list_value = selection.get("molecule_list")
    if list_value:
        listed = _listed_groups(_resolve(list_value, repo), str(dataset_cfg["split"]))
        by_split = {}
        chosen = []
        for molecule_id, row in enumerate(listed):
            split = row["split"]
            if split not in by_split:
                by_split[split] = _load_split(dataset_cfg, repo, split)
            data, groups = by_split[split]
            group_index = row["group_index"]
            if group_index < 0 or group_index >= len(groups):
                raise RuntimeError(f"{split} group_index {group_index} is outside the split")
            chosen.append((molecule_id, group_index, data, groups))
            generate_for_id[molecule_id] = row["n_generated"]
        eligible = [molecule_id for molecule_id, _, _, _ in chosen]
        n_small_ensemble = 0
        n_large = 0
        expected = selection.get("n_molecules")
        if expected is not None and int(expected) != len(chosen):
            raise RuntimeError(
                f"selection.n_molecules is {expected}, molecule list has {len(chosen)} runnable graphs."
            )
        jobs = chosen
        n_groups = sum(len(groups) for _, groups in by_split.values())
    else:
        data, groups = _load_split(dataset_cfg, repo, str(dataset_cfg["split"]))
        node = data["node_idx_array"]
        min_gold = int(selection["min_gold_conformers"])
        max_atoms = selection.get("max_atoms")
        eligible = []
        n_small_ensemble = 0
        n_large = 0
        for group_index, group in enumerate(groups):
            n_atoms = int(node[int(group[0]), 1] - node[int(group[0]), 0])
            if len(group) < min_gold:
                n_small_ensemble += 1
                continue
            if n_atoms < 3 or (max_atoms is not None and n_atoms > int(max_atoms)):
                n_large += 1
                continue
            eligible.append(group_index)
        n_molecules = int(selection["n_molecules"])
        if len(eligible) < n_molecules:
            raise RuntimeError(
                f"Need {n_molecules} test graphs with at least {min_gold} conformers "
                f"and atom limits, found {len(eligible)}."
            )
        generator = np.random.default_rng(int(selection["seed"]))
        picked = sorted(int(index) for index in generator.choice(eligible, size=n_molecules, replace=False))
        jobs = [(group_index, group_index, data, groups) for group_index in picked]
        n_groups = len(groups)
    atom_map = list(dataset_cfg["atom_map"])
    records = []
    for molecule_id, group_index, data, groups in jobs:
        raw = ranking.conformer_record(data, groups[group_index])
        atom_types = raw["atom_types"].float()
        if atom_types.ndim != 2 or atom_types.shape[1] != len(atom_map):
            raise RuntimeError(
                f"Group {group_index} atom-type width {tuple(atom_types.shape)} "
                f"does not match atom_map ({len(atom_map)})"
            )
        atom_index = atom_types.argmax(dim=-1).long()
        if torch.any(atom_types.sum(dim=-1) == 0):
            raise RuntimeError(f"Group {group_index} has an atom with no type")
        charges = raw["charges"].long()
        if int(charges.min()) < -2 or int(charges.max()) > 3:
            raise RuntimeError(f"Group {group_index} has a formal charge outside [-2, 3]")
        symbols = [atom_map[int(index)] for index in atom_index.tolist()]
        positions = raw["conformers"].float()
        if positions.shape[1] != len(symbols):
            raise RuntimeError(f"Group {group_index} coordinate width does not match the graph")
        records.append(
            {
                "molecule_id": int(molecule_id),
                "symbols": symbols,
                "atom_index": atom_index,
                "charges": charges,
                "bond_idxs": raw["bond_idxs"].long(),
                "bond_types": raw["bond_types"].long(),
                "positions": positions,
                "n_atoms": int(raw["n_atoms"]),
                "n_gold": int(positions.shape[0]),
                "n_generated": generate_for_id.get(molecule_id),
                "selection": {
                    "n_eligible": len(eligible),
                    "n_excluded_small_ensemble": n_small_ensemble,
                    "n_excluded_size": n_large,
                    "n_groups": n_groups,
                },
            }
        )
    return records


def graph_conditions(records: Sequence[dict]) -> List[GraphCondition]:
    """Drop gold coordinates before they can reach the sampler."""
    graphs = []
    for record in records:
        n_atoms = int(record["n_atoms"])
        graphs.append(
            GraphCondition(
                molecule_id=int(record["molecule_id"]),
                atom_index=record["atom_index"].long(),
                charge=record["charges"].long(),
                bond_idxs=record["bond_idxs"].long(),
                bond_types=record["bond_types"].long(),
                symbols=list(record["symbols"]),
                upper_bond_index=upper_bond_labels(n_atoms, record["bond_idxs"], record["bond_types"]),
            )
        )
    return graphs


def gold_payload(records: Sequence[dict]) -> dict:
    molecules = []
    for record in records:
        molecules.append(
            {
                "molecule_id": int(record["molecule_id"]),
                "symbols": list(record["symbols"]),
                "atom_index": record["atom_index"].long(),
                "charges": record["charges"].long(),
                "bond_idxs": record["bond_idxs"].long(),
                "bond_types": record["bond_types"].long(),
                "positions": record["positions"].float(),
                "n_gold": int(record["n_gold"]),
            }
        )
    return {"molecules": molecules, "role": "evaluation_only_not_used_for_sampling"}


def gold_by_id(payload: dict) -> Dict[int, dict]:
    return {int(molecule["molecule_id"]): molecule for molecule in payload["molecules"]}
