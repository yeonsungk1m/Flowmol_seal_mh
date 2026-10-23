#!/usr/bin/env python3
"""Score a GBI sweep directory written by ``gbi_eval.py sweep``.

For ``before.sdf`` and every ``<tag>.sdf``:
  - SampleAnalyzer metrics (validity, stability, PoseBusters with energy check)
  - MMFF energy drop under MMFF relaxation (lower = closer to a local minimum)
Paired against ``before.sdf`` by molecule index (record title):
  - fraction of molecules with the same graph
  - coordinate RMSD to the before pose (same-graph molecules, no alignment;
    GBI keeps the frame, so this is the displacement GBI applied)
  - median per-molecule change of MMFF energy drop

Writes <sweep_dir>/sweep_metrics.json and sweep_metrics.txt.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
from rdkit import Chem, RDLogger

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "tasknet"))
sys.path.insert(0, str(REPO_ROOT / "evaluation" / "fm3_evals" / "geometry"))

from flowmol.analysis.metrics import SampleAnalyzer
from flowmol.analysis.molecule_builder import SampledMolecule
from geom_utils.utils import compute_mmff_energy_drop

RDLogger.DisableLog("rdApp.*")

TABLE_KEYS = (
    "loss_energy",
    "same_graph",
    "disp_rmsd",
    "frac_valid_mols",
    "frac_mols_stable_valence",
    "pb_valid",
    "pb_internal_steric_clash",
    "pb_bond_lengths",
    "pb_bond_angles",
    "pb_internal_energy",
    "mmff_drop_med",
    "d_mmff_drop_med",
)


def read_sdf(path: Path) -> Dict[str, Chem.Mol]:
    mols = {}
    for mol in Chem.SDMolSupplier(str(path), sanitize=False, removeHs=False):
        if mol is not None:
            mols[mol.GetProp("_Name")] = mol
    return mols


def mmff_drop(mol: Chem.Mol) -> Optional[float]:
    copy = Chem.Mol(mol)
    try:
        Chem.SanitizeMol(copy)
    except Exception:
        return None
    if len(Chem.GetMolFrags(copy)) > 1:
        return None
    return compute_mmff_energy_drop(copy)


def graph_key(mol: Chem.Mol) -> str:
    return Chem.MolToSmiles(Chem.Mol(mol), canonical=True)


def score(
    analyzer: SampleAnalyzer,
    mols: Dict[str, Chem.Mol],
    ref: Optional[Dict[str, Chem.Mol]],
    ref_drop: Optional[Dict[str, float]],
) -> Tuple[dict, Dict[str, float]]:
    names = sorted(mols, key=int)
    sampled = [SampledMolecule.from_rdkit_mol(mols[n], explicit_aromaticity=False) for n in names]
    metrics = analyzer.analyze(sampled, posebusters=True, functional_validity=False)
    metrics = {k: float(v) for k, v in metrics.items() if isinstance(v, (int, float, np.integer, np.floating))}
    metrics["n_mols"] = float(len(names))

    drops = {}
    for n in names:
        d = mmff_drop(mols[n])
        if d is not None and math.isfinite(d):
            drops[n] = d
    metrics["mmff_drop_med"] = float(np.median(list(drops.values()))) if drops else float("nan")
    metrics["mmff_drop_mean"] = float(np.mean(list(drops.values()))) if drops else float("nan")

    if ref is not None:
        common = [n for n in names if n in ref]
        same = [n for n in common if graph_key(mols[n]) == graph_key(ref[n])
                and mols[n].GetNumAtoms() == ref[n].GetNumAtoms()]
        metrics["same_graph"] = len(same) / max(1, len(common))
        disp = []
        for n in same:
            a = mols[n].GetConformer().GetPositions()
            b = ref[n].GetConformer().GetPositions()
            disp.append(float(np.sqrt(((a - b) ** 2).sum(axis=1).mean())))
        metrics["disp_rmsd"] = float(np.mean(disp)) if disp else float("nan")
        metrics["disp_rmsd_max"] = float(np.max(disp)) if disp else float("nan")
        paired = [drops[n] - ref_drop[n] for n in common if n in drops and n in ref_drop]
        metrics["d_mmff_drop_med"] = float(np.median(paired)) if paired else float("nan")
        metrics["d_mmff_drop_mean"] = float(np.mean(paired)) if paired else float("nan")
        metrics["frac_mmff_drop_improved"] = (
            float(np.mean([p < 0 for p in paired])) if paired else float("nan")
        )
    return metrics, drops


def _fmt(value) -> str:
    if value is None:
        return "-"
    if isinstance(value, float) and not math.isfinite(value):
        return "nan"
    return f"{value:.4f}"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("sweep_dir", type=Path)
    p.add_argument("--processed_data_dir", type=Path, default=REPO_ROOT / "data/geom_full_kekulized")
    p.add_argument("--pb_workers", type=int, default=0)
    args = p.parse_args()

    sweep = json.loads((args.sweep_dir / "sweep.json").read_text())
    settings = sweep["settings"]
    analyzer = SampleAnalyzer(
        processed_data_dir=args.processed_data_dir, pb_energy=True, pb_workers=args.pb_workers
    )

    before = read_sdf(args.sweep_dir / "before.sdf")
    print(f"before.sdf: {len(before)} molecules", flush=True)
    before_metrics, before_drop = score(analyzer, before, None, None)
    first = next(iter(settings.values()), {})
    before_metrics["loss_energy"] = first.get("energy_before", float("nan"))
    before_metrics.update({"same_graph": 1.0, "disp_rmsd": 0.0, "d_mmff_drop_med": 0.0})

    rows = {"before": before_metrics}
    for tag, info in settings.items():
        path = args.sweep_dir / f"{tag}.sdf"
        print(f"{tag}.sdf", flush=True)
        metrics, _ = score(analyzer, read_sdf(path), before, before_drop)
        metrics["loss_energy"] = info.get("energy_after", float("nan"))
        rows[tag] = {**info, **metrics}

    (args.sweep_dir / "sweep_metrics.json").write_text(json.dumps(rows, indent=2))

    header = ["setting"] + list(TABLE_KEYS)
    table = [header]
    for tag, metrics in rows.items():
        table.append([tag] + [_fmt(metrics.get(k)) for k in TABLE_KEYS])
    widths = [max(len(r[i]) for r in table) for i in range(len(header))]
    lines = ["  ".join(c.ljust(widths[i]) for i, c in enumerate(r)) for r in table]
    lines.insert(1, "  ".join("-" * w for w in widths))
    text = (
        f"sweep_dir: {args.sweep_dir}\n"
        f"mode={sweep['mode']} n_mols={sweep['n_mols']} seed={sweep['seed']}\n"
        "disp_rmsd: mean coordinate displacement vs before (A), same-graph molecules\n"
        "d_mmff_drop_med: median per-molecule change of MMFF relaxation drop vs before "
        "(negative = closer to an MMFF minimum)\n\n"
        + "\n".join(lines) + "\n"
    )
    (args.sweep_dir / "sweep_metrics.txt").write_text(text)
    print(text, end="")


if __name__ == "__main__":
    main()
