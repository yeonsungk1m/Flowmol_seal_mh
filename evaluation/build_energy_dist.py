#!/usr/bin/env python
"""Build processed_data_dir/energy_dist.npz (MMFF energy histogram) for energy_js_div.

energy_dist.npz is NOT shipped with FlowMol releases / bits.csb.pitt.edu — only
train_reos_ring_counts.pkl is. For QM9 slurm/data/prepare_qm9.sh builds it in processed_data_dir;
for geom_full_kekulized we regenerate from the processed training set.

Usage:
  python evaluation/build_energy_dist.py --config configs/flowmol3.yml --n_mols 50000
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from rdkit import RDLogger
from tqdm import tqdm

from flowmol.analysis.metrics import SampleAnalyzer
from flowmol.analysis.molecule_builder import SampledMolecule
from flowmol.data_processing.utils import get_upper_edge_mask
from flowmol.model_utils.load import data_module_from_config, read_config_file
from flowmol.utils.divergences import save_reference_dist

RDLogger.DisableLog("rdApp.*")


def parse_args():
    p = argparse.ArgumentParser(description="Build energy_dist.npz for MMFF JS divergence")
    p.add_argument("--config", type=Path, default=Path("configs/flowmol3.yml"))
    p.add_argument("--n_mols", type=int, default=50000, help="Subsample size from train (None=all)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--n_bins", type=int, default=200)
    p.add_argument("--emin", type=float, default=-200.0)
    p.add_argument("--emax", type=float, default=500.0)
    p.add_argument("--output", type=Path, default=None, help="Default: <processed_data_dir>/energy_dist.npz")
    return p.parse_args()


def graph_to_mol(g, atom_type_map, fake_atoms: bool) -> SampledMolecule:
    for feat in "xace":
        data_src = g.edata if feat == "e" else g.ndata
        data_src[f"{feat}_1"] = data_src[f"{feat}_1_true"]
    g.edata["ue_mask"] = get_upper_edge_mask(g)
    return SampledMolecule(g, atom_type_map, fake_atoms=fake_atoms)


def main():
    args = parse_args()
    config = read_config_file(args.config)
    fake_atoms = config["mol_fm"].get("fake_atom_p", 0.0) > 0.0
    processed_data_dir = Path(config["dataset"]["processed_data_dir"])
    output = args.output or (processed_data_dir / "energy_dist.npz")

    data_module = data_module_from_config(config)
    data_module.setup(stage="fit")
    train_dataset = data_module.train_dataset

    rng = np.random.default_rng(args.seed)
    n_total = len(train_dataset)
    if args.n_mols is None or args.n_mols >= n_total:
        indices = np.arange(n_total)
    else:
        indices = rng.choice(n_total, size=args.n_mols, replace=False)

    analyzer = SampleAnalyzer(processed_data_dir=processed_data_dir, pb_energy=False)
    atom_map = config["dataset"]["atom_map"]

    energies = []
    for idx in tqdm(indices, desc="MMFF energies", mininterval=10):
        mol = graph_to_mol(train_dataset[int(idx)], atom_map, fake_atoms=fake_atoms)
        e = analyzer.compute_sample_energy([mol])
        if e:
            energies.extend(e)

    energies = np.asarray(energies, dtype=np.float64)
    bins = np.linspace(args.emin, args.emax, args.n_bins)
    counts, _ = np.histogram(energies, bins=bins, density=False)
    p = counts / max(counts.sum(), 1)

    output.parent.mkdir(parents=True, exist_ok=True)
    save_reference_dist(bins, p, output)
    print(f"wrote {output}")
    print(f"n_energies={len(energies)} in_bin_frac={p.sum():.6f} "
          f"mean={energies.mean():.2f} med={np.median(energies):.2f}")


if __name__ == "__main__":
    main()
