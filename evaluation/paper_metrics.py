"""Offline FlowMol3 paper metrics and QM9 angle reference.

No model inference on import. Training references are built only on explicit
evaluation execution. Existing evaluation outputs are never overwritten.
"""
import hashlib
import itertools
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import fcntl
from collections import defaultdict
import numpy as np
import torch
from rdkit import Chem
from rdkit.Chem import AllChem
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
# 2: FG/ring references built from the train graphs with make_mol (same
#    construction as generated samples) instead of SMILES; train reference row.
VERSION = 2


def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def make_mol(record):
    mol = Chem.RWMol()
    for symbol, charge in zip(record["atoms"], record["charges"]):
        atom = Chem.Atom(symbol)
        atom.SetFormalCharge(int(charge))
        mol.AddAtom(atom)
    kinds = [None, Chem.BondType.SINGLE, Chem.BondType.DOUBLE, Chem.BondType.TRIPLE, Chem.BondType.AROMATIC]
    for i, j, k in record["bonds"]:
        mol.AddBond(int(i), int(j), kinds[int(k)])
    mol = mol.GetMol()
    conf = Chem.Conformer(len(record["atoms"]))
    for i, xyz in enumerate(record["coords"].tolist()):
        conf.SetAtomPosition(i, xyz)
    mol.AddConformer(conf)
    return mol


def angle_values(record):
    """Reversal-invariant element/bond triplets, unique endpoints, radians."""
    xyz = np.asarray(record["coords"], dtype=float)
    neighbors = defaultdict(list)
    for i, j, kind in record["bonds"]:
        neighbors[int(i)].append((int(j), int(kind)))
        neighbors[int(j)].append((int(i), int(kind)))
    symbols = record["atoms"]
    result = []
    for center, ends in neighbors.items():
        for (left, lb), (right, rb) in itertools.combinations(ends, 2):
            ends_key = sorted(((symbols[left], lb), (symbols[right], rb)))
            key = json.dumps([symbols[center], *ends_key], separators=(",", ":"))
            u, v = xyz[left] - xyz[center], xyz[right] - xyz[center]
            un, vn = np.linalg.norm(u), np.linalg.norm(v)
            theta = None if min(un, vn) <= 1e-8 else float(np.arccos(np.clip(np.dot(u/un, v/vn), -1., 1.)))
            result.append((key, theta))
    return result


def load_rules():
    from useful_rdkit_utils.reos import REOS
    rules = REOS(active_rules=["Glaxo", "Dundee"]).active_rule_df
    rows = sorted(rules[["description", "rule_set_name", "smarts", "max"]].itertuples(index=False, name=None),
                  key=lambda r: f"{r[1]}::{r[0]}")
    names = [f"{rule}::{desc}" for desc, rule, _, _ in rows]
    patterns = [Chem.MolFromSmarts(smarts) for _, _, smarts, _ in rows]
    if any(p is None for p in patterns):
        raise ValueError("Invalid REOS SMARTS")
    return names, patterns, np.array([r[3] for r in rows]), rows


def fg_counts(mol, patterns):
    return np.array([len(mol.GetSubstructMatches(p)) for p in patterns], dtype=float)


def validity(mol):
    """Official largest-fragment validity and full-molecule sanitization; returns (valid, clean)."""
    valid = False
    try:
        fragments = Chem.GetMolFrags(mol, asMols=True, sanitizeFrags=False)
        largest = max(fragments, key=lambda m: m.GetNumAtoms())
        Chem.SanitizeMol(largest)
        Chem.MolToSmiles(largest)
        valid = True
    except Exception:
        pass
    try:
        clean = Chem.Mol(mol)
        Chem.SanitizeMol(clean)
    except Exception:
        clean = None
    return valid, clean


def reference(path, train_path, rules, ring_lookup):
    """Serialize builders across Slurm jobs; cache is keyed by data and rules."""
    names, patterns, maxima, rows = rules
    identity = {"version": VERSION, "train_sha256": digest(train_path), "rules": rows,
                "quantiles": [.005, .995], "angle_unit": "radian",
                "fg_ring_source": "train graphs via make_mol, full sanitization"}
    key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(str(path) + ".lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if path.exists():
            saved = torch.load(path, map_location="cpu", weights_only=False)
            if saved["identity_sha256"] != key:
                raise ValueError("Reference data/rules changed; use a different --reference-cache path")
            return saved
        data = torch.load(train_path, map_location="cpu", weights_only=False)
        symbols = ["C", "H", "N", "O", "F"]
        angles = defaultdict(list)
        instance_sum = np.zeros(len(names))
        flag_sum = np.zeros(len(names))
        valid, invalid, invalid_angles, largest_valid, ood_rings = 0, 0, 0, 0, 0
        for i, (lo, hi) in enumerate(tqdm(data["node_idx_array"].tolist(), desc="QM9 train reference")):
            el, eh = data["edge_idx_array"][i].tolist()
            record = {"coords": data["positions"][lo:hi],
                      "atoms": [symbols[j] for j in data["atom_types"][lo:hi].argmax(-1).tolist()],
                      "charges": data["atom_charges"][lo:hi],
                      "bonds": [(a, b, int(k)) for (a, b), k in
                                zip(data["bond_idxs"][el:eh].tolist(), data["bond_types"][el:eh].tolist())]}
            for group, theta in angle_values(record):
                if theta is None:
                    invalid_angles += 1
                else:
                    angles[group].append(theta)
            # Same molecule construction/sanitization as generated samples, so
            # FG Dev. and OOD Rings compare like with like (paper: train FG Dev. = 0).
            ok, mol = validity(make_mol(record))
            largest_valid += int(ok)
            if mol is None:
                invalid += 1
                continue
            counts = fg_counts(mol, patterns)
            instance_sum += counts
            flag_sum += counts > maxima
            ood_rings += sum(int(count == 0) for _, count in ring_lookup.process_mol(mol))
            valid += 1
        if not valid:
            raise ValueError("No valid training molecules for FG reference")
        total = valid + invalid
        saved = {"identity": identity, "identity_sha256": key, "fg_names": names,
                 "fg_instance_rates": instance_sum / valid, "fg_flag_rates": flag_sum / valid,
                 "train_valid": valid, "train_invalid": invalid, "invalid_angles": invalid_angles,
                 # Paper Table 1 "training data" row, on the same definitions.
                 "train_metrics": {"percent_valid": 100 * largest_valid / total,
                                   "percent_valid_full": 100 * valid / total,
                                   "fg_dev": 0.0, "fg_dev_instances": 0.0,
                                   "ood_rings": ood_rings / valid},
                 "angles": {k: {"lower": float(np.quantile(v, .005)), "upper": float(np.quantile(v, .995)),
                                "count": len(v)} for k, v in angles.items()}}
        with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".pt", delete=False) as tmp:
            temp_path = Path(tmp.name)
        try:
            torch.save(saved, temp_path)
            os.replace(temp_path, path)
        finally:
            temp_path.unlink(missing_ok=True)
        return saved


def angle_metric(record, reference):
    values = angle_values(record)
    errors, collapsed = [], 0
    for key, theta in values:
        entry = reference["angles"].get(key)
        if entry is None:
            continue
        if theta is None:
            collapsed += 1
            errors.append(float(np.pi))
        else:
            errors.append(max(entry["lower"]-theta, 0) + max(theta-entry["upper"], 0))
    return {"violation": float(np.mean(errors)) if errors else None,
            "supported_pairs": len(errors), "violating_pairs": sum(v > 0 for v in errors),
            "coverage": len(errors)/len(values) if values else None,
            "collapsed_angles": collapsed}


def relax(mol, output, index, timeout, executable, threads):
    """GFN2-xTB, all atoms, original atom correspondence; retain logs and failures."""
    folder = output / f"{index:05d}"
    folder.mkdir(parents=True, exist_ok=True)
    xyz = mol.GetConformer().GetPositions()
    symbols = [a.GetSymbol() for a in mol.GetAtoms()]
    lines = [str(len(symbols)), "generated coordinates, Angstrom"]
    lines += [f"{s} {p[0]:.12f} {p[1]:.12f} {p[2]:.12f}" for s, p in zip(symbols, xyz)]
    (folder / "input.xyz").write_text("\n".join(lines) + "\n")
    charge = sum(a.GetFormalCharge() for a in mol.GetAtoms())
    uhf = sum(a.GetNumRadicalElectrons() for a in mol.GetAtoms())
    cmd = [executable, "input.xyz", "--gfn", "2", "--opt", "--charge", str(charge),
           "--uhf", str(uhf), "--parallel", str(threads)]
    env = dict(os.environ, OMP_NUM_THREADS=str(threads), MKL_NUM_THREADS=str(threads))
    try:
        with open(folder / "xtb.log", "w") as log:
            result = subprocess.run(cmd, cwd=folder, env=env, stdout=log,
                                    stderr=subprocess.STDOUT, timeout=timeout)
        text = (folder / "xtb.log").read_text(errors="replace")
        if result.returncode or "GEOMETRY OPTIMIZATION CONVERGED" not in text.upper():
            raise ValueError("xTB optimization failed to converge")
        energy_lines = [line for line in text.splitlines() if "total energy gain" in line.lower()]
        match = re.search(r"([-+0-9.eEdD]+)\s+kcal/mol", energy_lines[-1]) if energy_lines else None
        if match is None:
            raise ValueError("Missing xTB total energy gain in kcal/mol")
        energy = -float(match.group(1).replace("D", "E").replace("d", "e"))
        opt_lines = (folder / "xtbopt.xyz").read_text().splitlines()
        if int(opt_lines[0]) != len(symbols):
            raise ValueError("Optimized atom count differs")
        atoms = [line.split() for line in opt_lines[2:2+len(symbols)]]
        if [line[0] for line in atoms] != symbols:
            raise ValueError("Optimized atom ordering differs")
        opt = Chem.Mol(mol)
        conf = opt.GetConformer()
        for i, line in enumerate(atoms):
            conf.SetAtomPosition(i, [float(v) for v in line[1:4]])
        # Same atom-index mapping and all-atom rigid alignment as FlowMol's script.
        rmsd = float(AllChem.AlignMol(Chem.Mol(mol), opt,
                                     atomMap=[(i, i) for i in range(len(symbols))]))
        if not np.isfinite(energy) or not np.isfinite(rmsd):
            raise ValueError("Nonfinite relaxation result")
        return {"delta_energy_kcal_mol": energy, "rmsd_angstrom": rmsd, "error": None}
    except (OSError, ValueError, IndexError, subprocess.TimeoutExpired) as exc:
        return {"delta_energy_kcal_mol": None, "rmsd_angstrom": None, "error": str(exc)}


def summarize_geometry(rows):
    eligible = [r for r in rows if r["violation"] is not None]
    coverage = [r["coverage"] for r in rows if r["coverage"] is not None]
    count = sum(r["supported_pairs"] for r in rows)
    return {"violation": float(np.mean([r["violation"] for r in eligible])) if eligible else None,
            "violation-rate": sum(r["violating_pairs"] for r in rows)/count if count else None,
            "violating-molecule-rate": sum(r["violating_pairs"] > 0 for r in eligible)/len(eligible) if eligible else None,
            "coverage": float(np.mean(coverage)) if coverage else None,
            "unevaluable": len(rows)-len(eligible)}
