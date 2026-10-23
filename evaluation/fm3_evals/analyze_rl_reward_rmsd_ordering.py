#!/usr/bin/env python3
"""Rank-match 5k generated samples using the FlowMol RL training reward.

Reward is the one in a FlowMol RL checkout (CVaR-DDPO / PPO finetune):
    R = 6.0 * (-E_GFN1-xTB)   # single-point on the generated pose

Not the SEAL loss-net. RMSD is the existing GFN2-xTB optimization displacement.

Requires FLOWMOL_RL_ROOT pointing at a FlowMol tree that has flowmol.rl.rewards.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

SEAL_REPO = Path(__file__).resolve().parents[2]
FLOWMOL_RL = Path(os.environ.get("FLOWMOL_RL_ROOT", SEAL_REPO))
sys.path.insert(0, str(FLOWMOL_RL))

import numpy as np
from rdkit import Chem, RDLogger
from scipy.stats import kendalltau, spearmanr

from flowmol.rl.rewards import reward_kwargs_from_config, xtb_stability_reward

RDLogger.DisableLog("rdApp.*")

RUNS = SEAL_REPO / "runs" / "runs_fm3"

# Same 5k inference SDFs as the previous eval. Reward scorer is independent of
# which generator produced them.
JOBS = [
    {
        "key": "baseline_topk1",
        "label": "Baseline · top-1",
        "model_dir": "fm3_baseline_4gpu_bdym62hw",
        "stem": "val_topk1_5k",
    },
    {
        "key": "seal_ace_topk1",
        "label": "SEAL ACE · top-1",
        "model_dir": "fm3_seal_ace_4gpu_ffvjnhmc",
        "stem": "val_topk1_5k",
    },
    {
        "key": "seal_dyn_topk1",
        "label": "SEAL dyn · top-1",
        "model_dir": "fm3_seal_dynamic_4gpu_8cz2qelu",
        "stem": "val_topk1_5k",
    },
    {
        "key": "seal_ew_topk1",
        "label": "SEAL ew=1e-2 · top-1",
        "model_dir": "fm3_seal_ew1e-2_4gpu_ic2jh6kz",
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

# Matches FlowMol RL config.yaml `reward:` block.
REWARD_CFG = {
    "fn": "xtb_stability",
    "scale": 6.0,
    "invalid_penalty": -50.0,
    "sanitize_fail_penalty": -50.0,
    "disconnected_penalty": -50.0,
    "require_sanitize": True,
    "require_connected": True,
    "mask_failure_reasons": ["null_mol", "xtb_no_energy", "xtb_non_finite_energy"],
    "n_workers": 16,
}


def load_paired_mols(init_sdf: Path, mini_sdf: Path, limit: Optional[int] = None):
    init_sup = Chem.SDMolSupplier(str(init_sdf), sanitize=False, removeHs=False)
    mini_sup = Chem.SDMolSupplier(str(mini_sdf), sanitize=False, removeHs=False)
    inits, rmsds, e_gains, n_atoms = [], [], [], []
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
        rmsds.append(rmsd)
        e_gains.append(e_gain)
        n_atoms.append(int(init_mol.GetNumAtoms()))
        if limit is not None and len(inits) >= limit:
            break
    return (
        inits,
        np.asarray(rmsds, dtype=np.float64),
        np.array([np.nan if v is None else v for v in e_gains], dtype=np.float64),
        np.asarray(n_atoms, dtype=np.int32),
    )


def _corr(x: np.ndarray, y: np.ndarray) -> Dict[str, Optional[float]]:
    mask = np.isfinite(x) & np.isfinite(y)
    n = int(mask.sum())
    if n < 3:
        return {
            "n": n,
            "spearman": None,
            "spearman_p": None,
            "kendall": None,
            "kendall_p": None,
            "pairwise_acc": None,
        }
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
        return (
            np.zeros(values.shape, dtype=np.int64),
            ["all"],
            [(float(np.nanmin(values)), float(np.nanmax(values)))],
        )
    idx = np.digitize(values, edges[1:-1], right=True)
    labels, ranges = [], []
    for b in range(edges.size - 1):
        labels.append(f"Q{b + 1}")
        ranges.append((float(edges[b]), float(edges[b + 1])))
    return idx, labels, ranges


def analyze_arrays(
    reward: np.ndarray,
    rmsd: np.ndarray,
    e_gain: np.ndarray,
    n_atoms: np.ndarray,
    ok: np.ndarray,
    n_bins: int,
) -> Dict:
    # Higher RL reward = more stable. Higher RMSD = worse geometry.
    # Agreement of "better/worse" is negative Spearman; we also report
    # Spearman(reward, -RMSD) as order-match with the same sign as "higher is better".
    overall_rmsd = _corr(reward, rmsd)
    overall_neg_rmsd = _corr(reward, -rmsd)
    overall_gain = _corr(reward, -e_gain)  # paper energy-drop = -energy_gain prop
    overall_natoms = _corr(reward, n_atoms.astype(np.float64))
    rmsd_natoms = _corr(rmsd, n_atoms.astype(np.float64))

    mask = ok & np.isfinite(reward) & np.isfinite(rmsd)
    bin_idx, labels, ranges = quantile_bins(reward[mask], n_bins)
    full_bins = np.full(reward.shape, -1, dtype=np.int64)
    full_bins[np.flatnonzero(mask)] = bin_idx

    bins = []
    for b, (lab, (lo, hi)) in enumerate(zip(labels, ranges)):
        m = full_bins == b
        c = _corr(reward[m], rmsd[m])
        c_match = _corr(reward[m], -rmsd[m])
        bins.append(
            {
                "label": lab,
                "reward_lo": lo,
                "reward_hi": hi,
                "n": int(m.sum()),
                "mean_reward": float(np.nanmean(reward[m])) if m.any() else None,
                "median_reward": float(np.nanmedian(reward[m])) if m.any() else None,
                "mean_rmsd": float(np.nanmean(rmsd[m])) if m.any() else None,
                "median_rmsd": float(np.nanmedian(rmsd[m])) if m.any() else None,
                "mean_n_atoms": float(np.mean(n_atoms[m])) if m.any() else None,
                "corr_rmsd": c,
                "corr_neg_rmsd": c_match,
            }
        )

    return {
        "n_paired": int(len(reward)),
        "n_xtb_ok": int(ok.sum()),
        "reward_mean_ok": float(np.nanmean(reward[ok])) if ok.any() else None,
        "reward_std_ok": float(np.nanstd(reward[ok])) if ok.any() else None,
        "rmsd_mean": float(np.nanmean(rmsd[ok])) if ok.any() else None,
        "rmsd_median": float(np.nanmedian(rmsd[ok])) if ok.any() else None,
        "overall_corr_rmsd": overall_rmsd,
        "overall_corr_neg_rmsd": overall_neg_rmsd,
        "overall_corr_energy_drop": overall_gain,
        "overall_corr_n_atoms": overall_natoms,
        "rmsd_corr_n_atoms": rmsd_natoms,
        "bins": bins,
    }


def run_job(job: Dict, n_workers: int, n_bins: int, limit: Optional[int], out_dir: Path) -> Dict:
    samples = RUNS / job["model_dir"] / "samples"
    init_sdf = samples / f"{job['stem']}_xtb_init.sdf"
    mini_sdf = samples / f"{job['stem']}_xtb_minimized.sdf"
    print(f"\n=== {job['key']} ===", flush=True)
    print(f"init: {init_sdf}", flush=True)

    inits, rmsds, e_gains, n_atoms = load_paired_mols(init_sdf, mini_sdf, limit=limit)
    print(f"paired mols with RMSD: {len(inits)}", flush=True)

    cfg = dict(REWARD_CFG)
    cfg["n_workers"] = n_workers
    reward_kw = reward_kwargs_from_config(cfg)
    rewards, metas = xtb_stability_reward(inits, **reward_kw)
    rewards = np.asarray(rewards, dtype=np.float64)
    ok = np.array([m.get("failure_reason") == "ok" for m in metas], dtype=bool)
    energies = np.array(
        [m.get("energy_hartree") if m.get("energy_hartree") is not None else np.nan for m in metas],
        dtype=np.float64,
    )
    if ok.any():
        print(f"xtb_ok={int(ok.sum())}/{len(inits)}  R_mean={float(np.nanmean(rewards[ok])):.2f}", flush=True)
    else:
        print(f"xtb_ok=0/{len(inits)}", flush=True)

    # Rank analysis on successful GFN1 scores only (penalties would dominate).
    r_ok = np.where(ok, rewards, np.nan)
    stats = analyze_arrays(r_ok, rmsds, e_gains, n_atoms, ok, n_bins=n_bins)
    stats.update(
        {
            "key": job["key"],
            "label": job["label"],
            "model_dir": job["model_dir"],
            "stem": job["stem"],
            "reward_fn": "xtb_stability",
            "reward_scale": float(REWARD_CFG["scale"]),
            "n_bins": n_bins,
            "reason_counts": {
                str(k): int(v)
                for k, v in zip(*np.unique([m.get("failure_reason", "unknown") for m in metas], return_counts=True))
            },
        }
    )

    npz_path = out_dir / f"{job['key']}_points.npz"
    np.savez_compressed(
        npz_path,
        reward=rewards,
        energy_hartree=energies,
        rmsd=rmsds,
        energy_gain=e_gains,
        n_atoms=n_atoms,
        ok=ok.astype(np.uint8),
    )
    stats["points_file"] = str(npz_path)
    return stats


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--out_dir", type=Path, default=SEAL_REPO / "evaluation" / "fm3_evals" / "rl_reward_rmsd_rank")
    p.add_argument("--n_bins", type=int, default=5)
    p.add_argument("--n_workers", type=int, default=16)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--keys", nargs="*", default=None)
    p.add_argument("--topk1_only", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    jobs = JOBS
    if args.topk1_only:
        jobs = [j for j in JOBS if j["stem"] == "val_topk1_5k"]
    if args.keys:
        want = set(args.keys)
        jobs = [j for j in jobs if j["key"] in want]
        missing = want - {j["key"] for j in jobs}
        if missing:
            raise SystemExit(f"unknown keys: {sorted(missing)}")

    print(
        f"reward = {REWARD_CFG['scale']} * (-E_GFN1)  n_workers={args.n_workers}  jobs={len(jobs)}",
        flush=True,
    )
    results = []
    for job in jobs:
        results.append(
            run_job(
                job,
                n_workers=args.n_workers,
                n_bins=args.n_bins,
                limit=args.limit,
                out_dir=args.out_dir,
            )
        )

    out_json = args.out_dir / "summary.json"
    payload = {
        "n_bins": args.n_bins,
        "limit": args.limit,
        "reward": REWARD_CFG,
        "note": (
            "R is the FlowMol RL finetune reward: 6 * (-E_GFN1-xTB) on the generated pose. "
            "Higher R = more stable. RMSD is GFN2-xTB opt displacement (lower = better). "
            "Negative Spearman(R, RMSD) means the two orderings agree on quality. "
            "corr_neg_rmsd = Spearman(R, -RMSD) is the same-sign order match. "
            "Bins are equal-count quantiles of R among xtb_ok samples (Q1 = lowest reward)."
        ),
        "jobs": results,
    }
    out_json.write_text(json.dumps(payload, indent=2))
    print(f"\nwrote {out_json}", flush=True)

    print(
        "\n{:<22} {:>6} {:>10} {:>10}  {}".format(
            "job", "n", "ρ(R,RMSD)", "ρ(R,-RMSD)", "ρ by reward quintile (vs RMSD)"
        )
    )
    for r in results:
        o = r["overall_corr_rmsd"]
        m = r["overall_corr_neg_rmsd"]
        bin_s = "  ".join(
            f"{b['label']}={b['corr_rmsd']['spearman']:.3f}"
            if b["corr_rmsd"]["spearman"] is not None
            else f"{b['label']}=NA"
            for b in r["bins"]
        )
        print(
            "{:<22} {:>6} {:>10.3f} {:>10.3f}  {}".format(
                r["key"],
                o["n"],
                o["spearman"] if o["spearman"] is not None else float("nan"),
                m["spearman"] if m["spearman"] is not None else float("nan"),
                bin_s,
            )
        )


if __name__ == "__main__":
    main()
