"""Shared paths, config, and molecule selection for conditional evaluation."""

from __future__ import annotations

import copy
import csv
import sys
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
CONDITIONAL = REPO / "evaluation" / "conditional_conformer"

for path in (CONDITIONAL, REPO, REPO / "tasknet"):
    entry = str(path)
    if entry not in sys.path:
        sys.path.insert(0, entry)


EXPECTED_COUNTS = {"val": 97, "test": 91, "conformers": 19629}


def load_yaml(path: Path) -> dict:
    with Path(path).open() as handle:
        config = yaml.load(handle, Loader=yaml.FullLoader)
    if not isinstance(config, dict):
        raise RuntimeError(f"{path} did not contain a config mapping")
    return config


def resolve(path_value: str, repo: Path = REPO) -> Path:
    path = Path(path_value)
    return path if path.is_absolute() else repo / path


def prepare_config(path: Path, smoke: bool = False) -> dict:
    config = load_yaml(path)
    if smoke:
        smoke_cfg = config["smoke"]
        config["sampling"]["n_timesteps"] = int(smoke_cfg["n_timesteps"])
        config["sampling"]["batch_size"] = int(smoke_cfg["batch_size"])
        config["metrics"]["rmsd_mode"] = smoke_cfg.get("rmsd_mode", "kabsch")
        config["metrics"]["compute_strain"] = False
        config["dataset"]["gold_source"] = smoke_cfg.get("gold_source", "processed")
        config["selection"]["limit"] = int(smoke_cfg["n_molecules"])
        config["selection"]["conformer_count_mode"] = "fixed"
        config["selection"]["conformers_per_molecule"] = int(smoke_cfg["conformers_per_molecule"])
        config["analyses"]["gbi"] = bool(smoke_cfg.get("gbi", False))
        if "gbi_iters" in smoke_cfg:
            config.setdefault("gbi", {})["num_iters"] = int(smoke_cfg["gbi_iters"])
    return config


def runnable_rows(list_path: Path) -> list:
    with Path(list_path).open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    chosen = []
    for row in rows:
        if not str(row.get("group_index", "")).strip():
            continue
        chosen.append(row)
    if not chosen:
        raise RuntimeError(f"No runnable graphs in {list_path}")
    return chosen


def assert_expected_counts(rows: list, expected: dict = None) -> dict:
    expected = expected or EXPECTED_COUNTS
    counts = {
        "val": sum(str(row["split"]) == "val" for row in rows),
        "test": sum(str(row["split"]) == "test" for row in rows),
        "conformers": sum(int(row["torsion_n_conformers"]) for row in rows),
        "generated": sum(int(row["n_generated_if_2x"]) for row in rows),
        "molecules": len(rows),
    }
    mismatches = {
        key: (counts[key], int(expected[key]))
        for key in ("val", "test", "conformers")
        if counts[key] != int(expected[key])
    }
    if mismatches:
        raise RuntimeError(
            "Conditional graph list does not match the Torsional Diffusion val/test subset. "
            f"Found {counts}, expected {expected}."
        )
    return counts


def apply_molecule_limit(config: dict) -> dict:
    """Honor selection.limit by writing a deterministic subset of the molecule list."""
    limit = config["selection"].get("limit")
    if not limit:
        return config
    config = copy.deepcopy(config)
    source = resolve(config["selection"]["molecule_list"])
    rows = runnable_rows(source)
    kept = rows[: int(limit)]
    if len(kept) < int(limit):
        raise RuntimeError(f"Requested {limit} graphs but the list only has {len(kept)}")
    destination = HERE / "results" / "_selection" / f"limit_{int(limit)}.csv"
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(kept)
    config["selection"]["molecule_list"] = str(destination)
    config["selection"]["n_molecules"] = len(kept)
    return config


def run_dir(config: dict, name: str) -> Path:
    root = config.get("output_dir") or "evaluation/Evaluation_conditional/results"
    return resolve(root) / name


def generated_file(config: dict, name: str) -> Path:
    return run_dir(config, name) / "generated" / "molecules.pt"


def gold_cache_path(config: dict) -> Path:
    return resolve(config["dataset"]["gold_cache"])


def conformer_counts(records, selection) -> list:
    mode = str(selection.get("conformer_count_mode", "fixed"))
    if mode == "fixed":
        count = int(selection["conformers_per_molecule"])
        return [count for _ in records]
    if mode == "listed":
        counts = []
        for record in records:
            count = record.get("n_generated")
            if count is None:
                raise RuntimeError(f"Molecule {record['molecule_id']} has no listed conformer count")
            counts.append(int(count))
        return counts
    raise ValueError(f"conformer_count_mode must be fixed or listed, got {mode!r}")


def run_spec(config: dict, name: str) -> dict:
    for spec in config["runs"]:
        if spec["name"] == name:
            return spec
    known = [spec["name"] for spec in config["runs"]]
    raise KeyError(f"Run {name!r} is not in the config. Known runs: {known}")
