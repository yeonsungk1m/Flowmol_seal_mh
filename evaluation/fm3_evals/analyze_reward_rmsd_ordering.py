#!/usr/bin/env python3
"""Rank-match generated samples: loss-net energy vs xTB RMSD, binned by energy.

For each 5k inference SDF that already has GFN2-xTB init/minimized pairs:
  1. Read per-molecule xTB RMSD (and energy_gain) from the minimized SDF.
  2. Score the generated (init) geometry with the same checkpoint's loss-net.
  3. Compare the two orderings overall and inside energy quantile bins.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tasknet"))

import dgl
import numpy as np
import torch
import torch.nn.functional as F
from rdkit import Chem, RDLogger
from scipy.stats import kendalltau, spearmanr

from flowmol.data_processing.utils import build_edge_idxs, get_batch_idxs
from flowmol.models.flowmol import FlowMol

RDLogger.DisableLog("rdApp.*")

RUNS = REPO / "runs" / "runs_fm3"

JOBS = [
    {
        "key": "seal_ace_topk1",
        "label": "SEAL ACE · top-1",
        "model_dir": "fm3_seal_ace_4gpu_ffvjnhmc",
        "stem": "val_topk1_5k",
    },
    {
        "key": "seal_ace_topk2",
        "label": "SEAL ACE · top-2",
        "model_dir": "fm3_seal_ace_4gpu_ffvjnhmc",
        "stem": "val_topk2_5k",
    },
    {
        "key": "seal_ace_topk3",
        "label": "SEAL ACE · top-3",
        "model_dir": "fm3_seal_ace_4gpu_ffvjnhmc",
        "stem": "val_topk3_5k",
    },
    {
        "key": "seal_dyn_topk1",
        "label": "SEAL dyn · top-1",
        "model_dir": "fm3_seal_dynamic_4gpu_8cz2qelu",
        "stem": "val_topk1_5k",
    },
    {
        "key": "seal_dyn_topk2",
        "label": "SEAL dyn · top-2",
        "model_dir": "fm3_seal_dynamic_4gpu_8cz2qelu",
        "stem": "val_topk2_5k",
    },
    {
        "key": "seal_dyn_topk3",
        "label": "SEAL dyn · top-3",
        "model_dir": "fm3_seal_dynamic_4gpu_8cz2qelu",
        "stem": "val_topk3_5k",
    },
    {
        "key": "seal_ew_topk1",
        "label": "SEAL ew=1e-2 · top-1",
        "model_dir": "fm3_seal_ew1e-2_4gpu_ic2jh6kz",
        "stem": "val_topk1_5k",
    },
    {
        "key": "seal_ew_topk2",
        "label": "SEAL ew=1e-2 · top-2",
        "model_dir": "fm3_seal_ew1e-2_4gpu_ic2jh6kz",
        "stem": "val_topk2_5k",
    },
    {
        "key": "seal_ew_topk3",
        "label": "SEAL ew=1e-2 · top-3",
        "model_dir": "fm3_seal_ew1e-2_4gpu_ic2jh6kz",
        "stem": "val_topk3_5k",
    },
]


def parse_checkpoint_from_metrics(metrics_txt: Path) -> Path:
    text = metrics_txt.read_text()
    m = re.search(r"^checkpoint:\s+(\S+)", text, flags=re.M)
    if not m:
        raise FileNotFoundError(f"no checkpoint: line in {metrics_txt}")
    ckpt = Path(m.group(1))
    if not ckpt.is_absolute():
        ckpt = REPO / ckpt
    return ckpt


def _try_kekulize(mol: Chem.Mol) -> Chem.Mol:
    mol = Chem.Mol(mol)
    try:
        Chem.SanitizeMol(mol)
        Chem.Kekulize(mol, clearAromaticFlags=True)
    except Exception:
        pass
    return mol


def rdkit_mol_to_complete_graph(
    mol: Chem.Mol,
    atom_type_map: List[str],
    n_atom_types: int,
    n_bond_types: int,
) -> Optional[dgl.DGLGraph]:
    """Rebuild a training-style complete graph from an RDKit mol (generated sample)."""
    mol = _try_kekulize(mol)
    n = mol.GetNumAtoms()
    if n < 2 or mol.GetNumConformers() == 0:
        return None

    atom_to_idx = {s: i for i, s in enumerate(atom_type_map)}
    type_idx = torch.empty(n, dtype=torch.long)
    charges = torch.empty(n, dtype=torch.long)
    for i, atom in enumerate(mol.GetAtoms()):
        sym = atom.GetSymbol()
        if sym not in atom_to_idx:
            return None
        type_idx[i] = atom_to_idx[sym]
        ch = int(atom.GetFormalCharge())
        if ch < -2 or ch > 3:
            return None
        charges[i] = ch

    pos = torch.tensor(mol.GetConformer().GetPositions(), dtype=torch.float32)
    pos = pos - pos.mean(dim=0, keepdim=True)

    adj = torch.zeros((n, n), dtype=torch.int64)
    for bond in mol.GetBonds():
        i = bond.GetBeginAtomIdx()
        j = bond.GetEndAtomIdx()
        bo = float(bond.GetBondTypeAsDouble())
        if abs(bo - 1.5) < 1e-6:
            bo = 1.0
        bt = int(round(bo))
        if bt <= 0 or bt >= n_bond_types:
            return None
        adj[i, j] = adj[j, i] = bt

    edges = build_edge_idxs(n)
    edge_labels = adj[edges[0], edges[1]]
    g = dgl.graph((edges[0], edges[1]), num_nodes=n)
    g.ndata["x_1"] = pos
    g.ndata["a_1_true"] = F.one_hot(type_idx, num_classes=n_atom_types).float()
    g.ndata["c_1_true"] = F.one_hot(charges + 2, num_classes=6).float()
    g.edata["e_1_true"] = F.one_hot(edge_labels, num_classes=n_bond_types).float()
    return g


def load_paired_mols(init_sdf: Path, mini_sdf: Path, limit: Optional[int] = None):
    init_sup = Chem.SDMolSupplier(str(init_sdf), sanitize=False, removeHs=False)
    mini_sup = Chem.SDMolSupplier(str(mini_sdf), sanitize=False, removeHs=False)
    inits, minis, rmsds, e_gains = [], [], [], []
    for init_mol, mini_mol in zip(init_sup, mini_sup):
        if init_mol is None or mini_mol is None:
            continue
        if not mini_mol.HasProp("RMSD"):
            continue
        try:
            rmsd = float(mini_mol.GetProp("RMSD"))
        except Exception:
            continue
        if not math.isfinite(rmsd):
            continue
        e_gain = None
        if mini_mol.HasProp("energy_gain"):
            try:
                e_gain = float(mini_mol.GetProp("energy_gain"))
            except Exception:
                e_gain = None
        inits.append(init_mol)
        minis.append(mini_mol)
        rmsds.append(rmsd)
        e_gains.append(e_gain)
        if limit is not None and len(inits) >= limit:
            break
    return inits, minis, np.asarray(rmsds, dtype=np.float64), e_gains


@torch.no_grad()
def score_mols(model: FlowMol, mols: List[Chem.Mol], device: torch.device, batch_size: int) -> np.ndarray:
    loss_net = model.loss_net
    if loss_net is None:
        raise RuntimeError("checkpoint has no loss_net")
    loss_net.eval()
    atom_type_map = list(model.atom_type_map)
    n_atom_types = int(model.n_atom_types)
    n_bond_types = int(model.n_bond_types)

    energies = np.full(len(mols), np.nan, dtype=np.float64)
    graphs: List[Tuple[int, dgl.DGLGraph]] = []
    for i, mol in enumerate(mols):
        g = rdkit_mol_to_complete_graph(mol, atom_type_map, n_atom_types, n_bond_types)
        if g is not None:
            graphs.append((i, g))

    for start in range(0, len(graphs), batch_size):
        chunk = graphs[start : start + batch_size]
        idxs = [i for i, _ in chunk]
        gs = [g.to(device) for _, g in chunk]
        bg = dgl.batch(gs)
        node_batch_idx, _ = get_batch_idxs(bg)
        kwargs = dict(
            positions=bg.ndata["x_1"],
            node_batch_idx=node_batch_idx,
            batch_num_nodes=bg.batch_num_nodes(),
            g=bg,
            topology=model.seal_topology,
        )
        if model.seal_input_mode == "coords_plus_gt_ace":
            kwargs["atom_types"] = bg.ndata["a_1_true"]
            kwargs["charges"] = bg.ndata["c_1_true"]
        e = loss_net(**kwargs).detach().float().cpu().numpy()
        energies[np.asarray(idxs)] = e
    return energies


def _corr(x: np.ndarray, y: np.ndarray) -> Dict[str, Optional[float]]:
    mask = np.isfinite(x) & np.isfinite(y)
    n = int(mask.sum())
    if n < 3:
        return {"n": n, "spearman": None, "spearman_p": None, "kendall": None, "kendall_p": None, "pairwise_acc": None}
    rho, rp = spearmanr(x[mask], y[mask])
    tau, tp = kendalltau(x[mask], y[mask])
    pairwise_acc = None if tau is None or not np.isfinite(tau) else float((tau + 1.0) / 2.0)
    return {
        "n": n,
        "spearman": None if rho is None or not np.isfinite(rho) else float(rho),
        "spearman_p": None if rp is None or not np.isfinite(rp) else float(rp),
        "kendall": None if tau is None or not np.isfinite(tau) else float(tau),
        "kendall_p": None if tp is None or not np.isfinite(tp) else float(tp),
        "pairwise_acc": pairwise_acc,
    }


def quantile_bins(values: np.ndarray, n_bins: int) -> Tuple[np.ndarray, List[str], List[Tuple[float, float]]]:
    qs = np.linspace(0.0, 1.0, n_bins + 1)
    edges = np.unique(np.quantile(values[np.isfinite(values)], qs))
    if edges.size < 3:
        labels = ["all"]
        ranges = [(float(np.nanmin(values)), float(np.nanmax(values)))]
        return np.zeros(values.shape, dtype=np.int64), labels, ranges
    # np.digitize with right=True puts equals-on-edge into the higher bin except the last
    idx = np.digitize(values, edges[1:-1], right=True)
    labels = []
    ranges = []
    n_eff = edges.size - 1
    for b in range(n_eff):
        lo, hi = float(edges[b]), float(edges[b + 1])
        labels.append(f"Q{b + 1}")
        ranges.append((lo, hi))
    return idx, labels, ranges


def analyze_arrays(energy: np.ndarray, rmsd: np.ndarray, e_gain: np.ndarray, n_bins: int) -> Dict:
    overall_rmsd = _corr(energy, rmsd)
    overall_gain = _corr(energy, e_gain)

    mask = np.isfinite(energy) & np.isfinite(rmsd)
    bin_idx, labels, ranges = quantile_bins(energy[mask], n_bins)
    full_bins = np.full(energy.shape, -1, dtype=np.int64)
    full_bins[np.flatnonzero(mask)] = bin_idx

    bins = []
    for b, (lab, (lo, hi)) in enumerate(zip(labels, ranges)):
        m = full_bins == b
        c = _corr(energy[m], rmsd[m])
        cg = _corr(energy[m], e_gain[m])
        bins.append(
            {
                "label": lab,
                "energy_lo": lo,
                "energy_hi": hi,
                "n": int(m.sum()),
                "mean_energy": float(np.nanmean(energy[m])) if m.any() else None,
                "median_energy": float(np.nanmedian(energy[m])) if m.any() else None,
                "mean_rmsd": float(np.nanmean(rmsd[m])) if m.any() else None,
                "median_rmsd": float(np.nanmedian(rmsd[m])) if m.any() else None,
                "mean_energy_gain": float(np.nanmean(e_gain[m])) if m.any() else None,
                "corr_rmsd": c,
                "corr_energy_gain": cg,
            }
        )

    return {
        "n_scored": int(np.isfinite(energy).sum()),
        "n_with_rmsd": int(mask.sum()),
        "energy_mean": float(np.nanmean(energy)),
        "energy_std": float(np.nanstd(energy)),
        "rmsd_mean": float(np.nanmean(rmsd)),
        "rmsd_median": float(np.nanmedian(rmsd)),
        "overall_corr_rmsd": overall_rmsd,
        "overall_corr_energy_gain": overall_gain,
        "bins": bins,
    }


def run_job(job: Dict, device: torch.device, batch_size: int, n_bins: int, limit: Optional[int], out_dir: Path) -> Dict:
    model_dir = RUNS / job["model_dir"]
    samples = model_dir / "samples"
    metrics_txt = samples / f"{job['stem']}_metrics.txt"
    init_sdf = samples / f"{job['stem']}_xtb_init.sdf"
    mini_sdf = samples / f"{job['stem']}_xtb_minimized.sdf"
    ckpt = parse_checkpoint_from_metrics(metrics_txt)

    print(f"\n=== {job['key']} ===", flush=True)
    print(f"ckpt: {ckpt}", flush=True)
    print(f"init: {init_sdf}", flush=True)

    inits, _minis, rmsds, e_gain_list = load_paired_mols(init_sdf, mini_sdf, limit=limit)
    e_gain = np.array([np.nan if v is None else v for v in e_gain_list], dtype=np.float64)
    print(f"paired mols with RMSD: {len(inits)}", flush=True)

    model = FlowMol.load_from_checkpoint(str(ckpt), map_location=device)
    model = model.to(device)
    model.eval()
    if model.loss_net is None:
        raise RuntimeError(f"{ckpt} has no loss_net")

    energy = score_mols(model, inits, device, batch_size=batch_size)
    n_ok = int(np.isfinite(energy).sum())
    print(f"scored {n_ok}/{len(inits)}  input_mode={model.seal_input_mode}", flush=True)

    stats = analyze_arrays(energy, rmsds, e_gain, n_bins=n_bins)
    stats.update(
        {
            "key": job["key"],
            "label": job["label"],
            "model_dir": job["model_dir"],
            "stem": job["stem"],
            "checkpoint": str(ckpt),
            "input_mode": model.seal_input_mode,
            "architecture": model.seal_config.get("architecture"),
            "energy_weight": float(model.seal_energy_weight),
            "n_bins": n_bins,
        }
    )

    npz_path = out_dir / f"{job['key']}_points.npz"
    np.savez_compressed(npz_path, energy=energy, rmsd=rmsds, energy_gain=e_gain)
    stats["points_file"] = str(npz_path)

    # drop model to free RAM before next ckpt
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return stats


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--out_dir", type=Path, default=REPO / "evaluation" / "fm3_evals" / "reward_rmsd_rank")
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--n_bins", type=int, default=5)
    p.add_argument("--limit", type=int, default=None, help="score only the first N paired mols (debug)")
    p.add_argument("--keys", nargs="*", default=None, help="subset of job keys")
    p.add_argument("--cpu", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.cpu or not torch.cuda.is_available():
        device = torch.device("cpu")
    else:
        device = torch.device("cuda:0")
    print(f"device={device}", flush=True)

    jobs = JOBS
    if args.keys:
        want = set(args.keys)
        jobs = [j for j in JOBS if j["key"] in want]
        missing = want - {j["key"] for j in jobs}
        if missing:
            raise SystemExit(f"unknown keys: {sorted(missing)}")

    results = []
    for job in jobs:
        results.append(
            run_job(
                job,
                device=device,
                batch_size=args.batch_size,
                n_bins=args.n_bins,
                limit=args.limit,
                out_dir=args.out_dir,
            )
        )

    out_json = args.out_dir / "summary.json"
    payload = {
        "n_bins": args.n_bins,
        "limit": args.limit,
        "device": str(device),
        "note": (
            "E_net is the training loss-net energy (lower = better / higher reward). "
            "RMSD is GFN2-xTB optimization displacement of the generated pose (lower = better). "
            "Positive Spearman/Kendall means the two orderings agree. "
            "Bins are equal-count quantiles of E_net (Q1 = lowest energy)."
        ),
        "jobs": results,
    }
    out_json.write_text(json.dumps(payload, indent=2))
    print(f"\nwrote {out_json}", flush=True)

    # compact stdout table
    print("\n{:<22} {:>6} {:>8} {:>8}  {}".format("job", "n", "ρ_all", "τ_all", "ρ by E_net quintile"))
    for r in results:
        o = r["overall_corr_rmsd"]
        bin_s = "  ".join(
            f"{b['label']}={b['corr_rmsd']['spearman']:.3f}" if b["corr_rmsd"]["spearman"] is not None else f"{b['label']}=NA"
            for b in r["bins"]
        )
        print(
            "{:<22} {:>6} {:>8.3f} {:>8.3f}  {}".format(
                r["key"],
                o["n"],
                o["spearman"] if o["spearman"] is not None else float("nan"),
                o["kendall"] if o["kendall"] is not None else float("nan"),
                bin_s,
            )
        )


if __name__ == "__main__":
    main()
