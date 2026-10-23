#!/usr/bin/env python3
"""Probe how loss nets score generated molecules.

One generator checkpoint samples N molecules. Every loss net in
--loss_checkpoints (the ``loss_net.*`` weights of each ckpt) then reports:

  - energy level on the samples
  - Spearman correlation of energy with MMFF relaxation drop (quality proxy,
    lower = closer to an MMFF minimum), per-atom drop, and atom count
  - line scan: mean energy change when every molecule moves s Angstrom RMS
    along its own -grad E or along a random direction

Writes --out_json.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from rdkit import Chem, RDLogger
from scipy.stats import spearmanr

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "tasknet"))
sys.path.insert(0, str(REPO_ROOT / "evaluation" / "fm3_evals" / "geometry"))

from flowmol.analysis import gbi
from flowmol.data_processing.utils import get_batch_idxs
from geom_utils.utils import compute_mmff_energy_drop

RDLogger.DisableLog("rdApp.*")
STEPS = (1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 0.1, 0.3)


def unit_rms(d, node_batch_idx, batch_size, fake):
    d = gbi.remove_com(d, node_batch_idx, batch_size)
    if fake is not None:
        d = d.clone()
        d[fake] = 0
    sq = torch.zeros(batch_size, device=d.device).scatter_add(0, node_batch_idx, (d ** 2).sum(-1))
    cnt = torch.zeros(batch_size, device=d.device).scatter_add(
        0, node_batch_idx, torch.ones_like(node_batch_idx, dtype=d.dtype)
    )
    return d / (sq / cnt).sqrt().clamp(min=1e-12)[node_batch_idx].unsqueeze(-1)


def mmff_drop(mol):
    if mol is None:
        return None
    copy = Chem.Mol(mol)
    try:
        Chem.SanitizeMol(copy)
    except Exception:
        return None
    if len(Chem.GetMolFrags(copy)) > 1:
        return None
    return compute_mmff_energy_drop(copy)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--generator", required=True)
    p.add_argument("--loss_checkpoints", nargs="+", required=True)
    p.add_argument("--n_mols", type=int, default=128)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--n_timesteps", type=int, default=250)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out_json", required=True)
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    model = gbi.load_model(args.generator, None, device)

    graphs = []
    remaining = args.n_mols
    with torch.no_grad():
        while remaining > 0:
            n_atoms = model.sample_n_atoms(min(remaining, args.batch_size)).cpu()
            prior = gbi.sample_prior_graph(model, n_atoms, device)
            g, nb, um = gbi.graph_from_prior(prior, device)
            graphs.append(gbi.integrate_graph(model, g, nb, um, args.n_timesteps))
            remaining -= len(n_atoms)

    mols, n_real_atoms = [], []
    for g in graphs:
        for m in gbi.molecules_from_snapshot(model, gbi.snapshot_molecules(g)):
            mols.append(m.rdkit_mol)
            n_real_atoms.append(m.num_atoms)
    drops = [mmff_drop(m) for m in mols]
    ok = np.array([d is not None and np.isfinite(d) for d in drops])
    drop_arr = np.array([d if d is not None else np.nan for d in drops], dtype=float)
    n_arr = np.array(n_real_atoms, dtype=float)
    print(f"sampled {len(mols)}  mmff ok {ok.sum()}  mmff drop median {np.nanmedian(drop_arr):.3f}", flush=True)

    results = {}
    for ckpt in args.loss_checkpoints:
        gbi.load_loss_net_weights(model, ckpt)
        energies = []
        scan_grad = {s: [] for s in STEPS}
        scan_rand = {s: [] for s in STEPS}
        for g in graphs:
            y = g.ndata["x_1"].detach()
            nb, _ = get_batch_idxs(g)
            bsz = g.batch_size
            fake = gbi._fake_mask(model, g)
            y_leaf = y.clone().requires_grad_(True)
            with torch.enable_grad():
                e0 = gbi.molecule_energy(model, g, y_leaf)
                grad = torch.autograd.grad(e0.sum(), y_leaf)[0]
            e0 = e0.detach()
            energies.append(e0.cpu())
            dg = unit_rms(-grad, nb, bsz, fake)
            dr = unit_rms(torch.randn_like(y), nb, bsz, fake)
            with torch.no_grad():
                for s in STEPS:
                    scan_grad[s].append((gbi.molecule_energy(model, g, y + s * dg) - e0).cpu())
                    scan_rand[s].append((gbi.molecule_energy(model, g, y + s * dr) - e0).cpu())
        e = torch.cat(energies).numpy()
        rho_drop = spearmanr(e[ok], drop_arr[ok]).correlation
        rho_drop_pa = spearmanr(e[ok], (drop_arr / n_arr)[ok]).correlation
        rho_n = spearmanr(e, n_arr).correlation
        res = {
            "energy_mean": float(e.mean()),
            "energy_median": float(np.median(e)),
            "energy_p10_p90": [float(np.percentile(e, 10)), float(np.percentile(e, 90))],
            "spearman_energy_vs_mmff_drop": float(rho_drop),
            "spearman_energy_vs_mmff_drop_per_atom": float(rho_drop_pa),
            "spearman_energy_vs_n_atoms": float(rho_n),
            "line_scan": {
                f"{s:g}": {
                    "grad_dE_mean": float(torch.cat(scan_grad[s]).mean()),
                    "grad_frac_down": float((torch.cat(scan_grad[s]) < 0).float().mean()),
                    "rand_dE_mean": float(torch.cat(scan_rand[s]).mean()),
                    "rand_frac_down": float((torch.cat(scan_rand[s]) < 0).float().mean()),
                }
                for s in STEPS
            },
        }
        results[Path(ckpt).name] = res
        print(f"\n== {Path(ckpt).name}", flush=True)
        print(f"energy mean {res['energy_mean']:.4f} median {res['energy_median']:.4f} "
              f"p10-p90 {res['energy_p10_p90'][0]:.4f}-{res['energy_p10_p90'][1]:.4f}")
        print(f"spearman E vs mmff_drop {rho_drop:+.3f}  vs drop/atom {rho_drop_pa:+.3f}  vs n_atoms {rho_n:+.3f}")
        print(f"{'step':>8} {'dE -grad':>10} {'down':>6} {'dE rand':>10} {'down':>6}")
        for s in STEPS:
            r = res["line_scan"][f"{s:g}"]
            print(f"{s:>8g} {r['grad_dE_mean']:>10.5f} {r['grad_frac_down']:>6.2f} "
                  f"{r['rand_dE_mean']:>10.5f} {r['rand_frac_down']:>6.2f}", flush=True)

    out = {
        "generator": args.generator,
        "n_mols": len(mols),
        "n_mmff_ok": int(ok.sum()),
        "mmff_drop_median": float(np.nanmedian(drop_arr)),
        "loss_nets": results,
    }
    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(out, indent=2))
    print(f"\nWrote {args.out_json}")


if __name__ == "__main__":
    main()
