#!/usr/bin/env python
"""Build processed_data_dir/{split}_geometry_stats.pkl: the geometry reference for Megalodon's 3D
distributional metrics (bond_length_w1, bond_angle_w1, dihedral_w1). The metrics read the test
split's file (megalodon_metrics.GEOMETRY_STATS_FILE).

Bond lengths, bond angles and torsions of every molecule in the split, collected with Megalodon's own
functions and filtering (valid molecules, kekulized), in its {key: [values, count]} format.
Megalodon's own evaluation uses the train split by default (scripts/sample.py --statistics_split train).

Usage:
  python -u evaluation/build_geometry_stats.py --config configs/experiments/qm9/flowmol/baseline.yaml
"""
from __future__ import annotations

import argparse
import pickle
import sys
from pathlib import Path

from rdkit import RDLogger
from tqdm import tqdm

from flowmol.analysis.megalodon_metrics import GEOMETRY_STATS_FILE, reference_geometry, to_megalodon
from flowmol.analysis.molecule_builder import SampledMolecule
from flowmol.data_processing.utils import get_upper_edge_mask
from flowmol.model_utils.load import data_module_from_config, read_config_file

RDLogger.DisableLog("rdApp.*")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--config", type=Path, required=True, help="a training config (builds the data module)")
    p.add_argument("--split", default="test", choices=["train", "val", "test"],
                   help=f"reference split (default test; the metrics read {GEOMETRY_STATS_FILE})")
    p.add_argument("--output", type=Path, default=None, help="Default: <processed_data_dir>/<split>_geometry_stats.pkl")
    return p.parse_args()


def main():
    args = parse_args()
    config = read_config_file(args.config)
    config["mol_fm"]["fake_atom_p"] = 0.0  # gold molecules only
    processed_data_dir = Path(config["dataset"]["processed_data_dir"])
    output = args.output or processed_data_dir / f"{args.split}_geometry_stats.pkl"
    atom_map = config["dataset"]["atom_map"]

    dataset = data_module_from_config(config).load_dataset(args.split)

    rdkit_mols = []
    for idx in tqdm(range(len(dataset)), desc=f"{args.split} molecules", file=sys.stdout):
        g = dataset[idx]
        for feat in "xace":
            src = g.edata if feat == "e" else g.ndata
            src[f"{feat}_1"] = src[f"{feat}_1_true"]
        g.edata["ue_mask"] = get_upper_edge_mask(g)
        mol = SampledMolecule(g, list(atom_map), ctmc_mol=False, fake_atoms=False)
        rdkit_mols.append(to_megalodon(mol).rdkit_mol)

    stats = reference_geometry(rdkit_mols)
    output.parent.mkdir(parents=True, exist_ok=True)
    with open(output, "wb") as f:
        pickle.dump(stats, f)
    print(f"wrote {output}: " + ", ".join(
        f"{k} {sum(v[1] for v in d.values())} values in {len(d)} groups" for k, d in stats.items()))


if __name__ == "__main__":
    main()
