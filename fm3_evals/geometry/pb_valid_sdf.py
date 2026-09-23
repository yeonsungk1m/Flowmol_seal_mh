#!/usr/bin/env python3
"""PoseBusters metrics on an SDF, matching test.py / SampleAnalyzer.analyze().

Used to score xTB-minimized structures with the same pb_energy='mol' config
as the pre-minimization PB-valid numbers.
"""
from __future__ import annotations

import argparse
import math
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit import RDLogger
from rdkit.Chem import rdDetermineBonds
from rdkit.Geometry import Point3D

from flowmol.analysis.metrics import SampleAnalyzer
from flowmol.utils.path import flowmol_root

RDLogger.DisableLog("rdApp.*")


def pb_metrics_from_df(df_pb, n_total: int | None = None) -> dict:
    n_scored = int(df_pb.shape[0])
    if n_total is None:
        n_total = n_scored
    n_pb_valid = 0
    if n_scored > 0:
        n_pb_valid = int(df_pb[df_pb["sanitization"] == True].values.astype(bool).all(axis=1).sum())
    pb_results = {}
    if n_scored > 0:
        for key in df_pb.columns:
            pb_results[f"pb_{key}"] = float(df_pb[key].sum() / n_total)
    pb_results["pb_valid"] = float(n_pb_valid / n_total) if n_total else 0.0
    pb_results["pb_valid_among_scored"] = float(n_pb_valid / n_scored) if n_scored else 0.0
    pb_results["n_scored"] = float(n_scored)
    pb_results["n_unscored"] = float(max(0, n_total - n_scored))
    return pb_results


def load_sdf_mols(path: Path):
    suppl = Chem.SDMolSupplier(str(path), sanitize=False, removeHs=False)
    mols = []
    n_none = 0
    for mol in suppl:
        if mol is None:
            n_none += 1
            continue
        mols.append(mol)
    return mols, n_none


def copy_coords(topo_mol: Chem.Mol, coord_mol: Chem.Mol) -> Chem.Mol:
    """Keep generated topology; replace coordinates with the minimized conformer."""
    if topo_mol.GetNumAtoms() != coord_mol.GetNumAtoms():
        raise ValueError(
            f"atom count mismatch: topology {topo_mol.GetNumAtoms()} vs coords {coord_mol.GetNumAtoms()}"
        )
    mol = Chem.Mol(topo_mol)
    dst = mol.GetConformer()
    src = coord_mol.GetConformer()
    for i in range(mol.GetNumAtoms()):
        if topo_mol.GetAtomWithIdx(i).GetSymbol() != coord_mol.GetAtomWithIdx(i).GetSymbol():
            raise ValueError(f"atom {i} symbol mismatch")
        p = src.GetAtomPosition(i)
        dst.SetAtomPosition(i, Point3D(p.x, p.y, p.z))
    return mol


def formal_charge(mol: Chem.Mol) -> int:
    return int(sum(atom.GetFormalCharge() for atom in mol.GetAtoms()))


def perceive_bonds_from_coords(charge_mol: Chem.Mol, coord_mol: Chem.Mol) -> Chem.Mol:
    """Discard existing bonds; assign connectivity and orders from 3D coordinates."""
    if charge_mol.GetNumAtoms() != coord_mol.GetNumAtoms():
        raise ValueError(
            f"atom count mismatch: charge {charge_mol.GetNumAtoms()} vs coords {coord_mol.GetNumAtoms()}"
        )
    rw = Chem.RWMol()
    conf = Chem.Conformer(coord_mol.GetNumAtoms())
    src = coord_mol.GetConformer()
    for i, atom in enumerate(coord_mol.GetAtoms()):
        if charge_mol.GetAtomWithIdx(i).GetSymbol() != atom.GetSymbol():
            raise ValueError(f"atom {i} symbol mismatch")
        rw.AddAtom(Chem.Atom(atom.GetAtomicNum()))
        p = src.GetAtomPosition(i)
        conf.SetAtomPosition(i, Point3D(p.x, p.y, p.z))
    rw.AddConformer(conf, assignId=True)
    mol = rw.GetMol()
    rdDetermineBonds.DetermineBonds(mol, charge=formal_charge(charge_mol), embedChiral=False)
    Chem.SanitizeMol(mol)
    return mol


def main():
    p = argparse.ArgumentParser(description="PoseBusters validity on an SDF file")
    p.add_argument("--sdf", type=Path, required=True, help="SDF whose topology is used (generated mols)")
    p.add_argument(
        "--coords_sdf",
        type=Path,
        default=None,
        help="If set, copy 3D coords from this SDF (e.g. xTB minimized) onto --sdf topology",
    )
    p.add_argument(
        "--perceive_bonds",
        action="store_true",
        help="Rebuild bonds from --coords_sdf (or --sdf) coordinates with RDKit DetermineBonds",
    )
    p.add_argument("--output", type=Path, default=None, help="metrics txt/pkl stem; default <sdf>_pb_metrics")
    p.add_argument("--n_subsets", type=int, default=5)
    p.add_argument("--pb_workers", type=int, default=0)
    p.add_argument("--processed_data_dir", type=Path, default=None)
    p.add_argument("--n_mols", type=int, default=None, help="optional cap for debugging")
    args = p.parse_args()

    processed = args.processed_data_dir
    if processed is None:
        processed = Path(flowmol_root()) / "data" / "geom_full_kekulized"

    mols, n_none = load_sdf_mols(args.sdf)
    n_coord_none = 0
    n_coord_skip = 0
    n_perceive_fail = 0
    coord_mols = None
    if args.coords_sdf is not None:
        coord_mols, n_coord_none = load_sdf_mols(args.coords_sdf)
        if len(coord_mols) != len(mols):
            raise SystemExit(
                f"mol count mismatch: topology {len(mols)} vs coords {len(coord_mols)}"
            )
    if args.n_mols is not None:
        mols = mols[: args.n_mols]
        if coord_mols is not None:
            coord_mols = coord_mols[: args.n_mols]

    n_input = len(mols)
    scored: list[Chem.Mol | None] = []
    if args.perceive_bonds:
        xyz_mols = coord_mols if coord_mols is not None else mols
        for charge_mol, xyz in zip(mols, xyz_mols):
            try:
                scored.append(perceive_bonds_from_coords(charge_mol, xyz))
            except Exception as exc:
                n_perceive_fail += 1
                scored.append(None)
                if n_perceive_fail <= 10:
                    print(f"skip bond perception: {exc}", flush=True)
        src = args.coords_sdf if args.coords_sdf is not None else args.sdf
        print(
            f"perceived bonds from {src} coordinates "
            f"(ok={n_input - n_perceive_fail} fail={n_perceive_fail})",
            flush=True,
        )
    elif coord_mols is not None:
        for topo, xyz in zip(mols, coord_mols):
            try:
                scored.append(copy_coords(topo, xyz))
            except ValueError as exc:
                n_coord_skip += 1
                scored.append(None)
                print(f"skip coord copy: {exc}", flush=True)
        print(
            f"copied coords from {args.coords_sdf} onto {args.sdf} topology "
            f"(skipped={n_coord_skip})",
            flush=True,
        )
    else:
        scored = list(mols)
    print(f"loaded {n_input} mols from {args.sdf} (skipped_none={n_none})", flush=True)
    if n_input == 0:
        raise SystemExit(f"no molecules in {args.sdf}")

    analyzer = SampleAnalyzer(
        processed_data_dir=processed,
        pb_energy=True,
        pb_workers=args.pb_workers,
    )

    def bust_items(items: list[Chem.Mol | None]) -> dict:
        chunk = [m for m in items if m is not None]
        if chunk:
            df_pb = analyzer.buster.bust(chunk, None, None)
        else:
            df_pb = pd.DataFrame()
        return pb_metrics_from_df(df_pb, n_total=len(items))

    n_subsets = max(1, int(args.n_subsets))
    if n_subsets == 1:
        print("running posebusters", flush=True)
        metrics = bust_items(scored)
    else:
        mols_per_subset = n_input / n_subsets
        subset_metrics = []
        for i in range(n_subsets):
            start_idx = int(i * mols_per_subset)
            end_idx = min(int(start_idx + mols_per_subset), n_input)
            chunk = scored[start_idx:end_idx]
            n_fail = sum(m is None for m in chunk)
            print(
                f"running posebusters subset {i + 1}/{n_subsets} "
                f"[{start_idx}:{end_idx}] scored={len(chunk) - n_fail} unscored={n_fail}",
                flush=True,
            )
            subset_metrics.append(bust_items(chunk))
        all_keys = sorted({k for d in subset_metrics for k in d})
        metrics = {}
        for key in all_keys:
            vals = np.array([d.get(key, 0.0) for d in subset_metrics], dtype=np.float64)
            std = vals.std()
            ci95 = 1.96 * std / math.sqrt(len(vals)) if len(vals) > 1 else 0.0
            metrics[key] = float(vals.mean())
            metrics[f"{key}_ci95"] = float(ci95)

    metrics["n_mols"] = float(n_input)
    metrics["n_sdf_none"] = float(n_none)
    metrics["n_coord_none"] = float(n_coord_none)
    metrics["n_coord_skip"] = float(n_coord_skip)
    metrics["n_perceive_fail"] = float(n_perceive_fail)
    metrics["perceive_bonds"] = float(args.perceive_bonds)
    metrics["sdf"] = str(args.sdf)
    if args.coords_sdf is not None:
        metrics["coords_sdf"] = str(args.coords_sdf)

    out_stem = args.output
    if out_stem is None:
        out_stem = args.sdf.with_name(f"{args.sdf.stem}_pb_metrics")
    else:
        out_stem = Path(out_stem)
        if out_stem.suffix:
            out_stem = out_stem.with_suffix("")

    txt_path = out_stem.with_suffix(".txt")
    pkl_path = out_stem.with_suffix(".pkl")
    with open(txt_path, "w") as f:
        for k, v in metrics.items():
            f.write(f"{k}: {v}\n")
    with open(pkl_path, "wb") as f:
        pickle.dump(metrics, f)

    pb = metrics.get("pb_valid")
    ci = metrics.get("pb_valid_ci95")
    print(f"pb_valid: {pb}" + (f" ± {ci}" if ci is not None else ""), flush=True)
    print(f"wrote {txt_path}", flush=True)


if __name__ == "__main__":
    main()
