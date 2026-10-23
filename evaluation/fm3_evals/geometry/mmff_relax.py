"""MMFF stand-in for the paper's GFN2-xTB relaxation metrics (Med. dE_relax, Med. Relax RMSD).

Each valid molecule (sanitizes, one fragment) is MMFF94-optimized; we record the energy drop
E_before - E_after (kcal/mol) and the all-atom RMSD between the generated and relaxed geometry.
Molecules are split into n_subsets in file order; per-subset medians are reported as mean and
ci95 over subsets, as in rmsd_energy.py.

Usage:
  python fm3_evals/geometry/mmff_relax.py --sdf outputs/<jobid>/best_5k.sdf --n_subsets 5
"""
import argparse
import pickle
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem
from tqdm import tqdm

from geom_utils.utils import is_valid

RDLogger.DisableLog('rdApp.*')


def relax(mol, max_iters=1000):
    """Return (energy drop, RMSD) after MMFF94 optimization, or the reason it was skipped."""
    if not is_valid(mol):
        return 'invalid'
    props = AllChem.MMFFGetMoleculeProperties(mol, mmffVariant='MMFF94')
    if props is None:
        return 'no_mmff_params'
    opt = Chem.Mol(mol)
    ff = AllChem.MMFFGetMoleculeForceField(opt, props)
    e_before = ff.CalcEnergy()
    if ff.Minimize(maxIts=max_iters) != 0:
        return 'not_converged'
    e_after = ff.CalcEnergy()
    rmsd = AllChem.AlignMol(opt, mol)
    return e_before - e_after, rmsd


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument('--sdf', type=Path, required=True)
    p.add_argument('--n_subsets', type=int, default=5)
    p.add_argument('--output', type=Path, default=None, help='Default: <sdf stem>_mmff_relax.{txt,pkl}')
    args = p.parse_args()

    mols = list(Chem.SDMolSupplier(str(args.sdf), sanitize=False, removeHs=False))
    skipped = Counter()
    per_mol = []  # (subset index, dE, rmsd)
    subset_size = len(mols) // args.n_subsets
    for i, mol in enumerate(tqdm(mols, desc='MMFF relax', mininterval=0.1 if sys.stderr.isatty() else 30)):
        if mol is None:
            skipped['unreadable'] += 1
            continue
        out = relax(mol)
        if isinstance(out, str):
            skipped[out] += 1
            continue
        per_mol.append((min(i // subset_size, args.n_subsets - 1), *out))

    arr = np.array(per_mol, dtype=float).reshape(-1, 3)  # (subset, dE, rmsd); empty if nothing relaxed -> NaN medians
    results = {}
    for name, col in (('med_mmff_dE_relax', 1), ('med_mmff_relax_rmsd', 2)):
        medians = np.array([np.median(arr[arr[:, 0] == s, col]) for s in range(args.n_subsets)])
        results[name] = medians.mean()
        results[f'{name}_ci95'] = 1.96 * medians.std() / np.sqrt(len(medians))
    results['n_relaxed'] = len(per_mol)
    results.update({f'n_skipped_{k}': v for k, v in skipped.items()})

    out = args.output or args.sdf.with_name(f'{args.sdf.stem}_mmff_relax')
    with open(out.with_suffix('.pkl'), 'wb') as f:
        pickle.dump(results, f)
    with open(out.with_suffix('.txt'), 'w') as f:
        for k, v in results.items():
            f.write(f'{k}: {v}\n')
            print(f'{k}: {v}')
    print(f'Wrote {out.with_suffix(".txt")}')


if __name__ == '__main__':
    main()
