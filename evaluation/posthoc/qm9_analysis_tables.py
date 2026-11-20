"""QM9 analysis tables from finished runs (no sampling, no training). Rank-1 checkpoint everywhere
(the best val_total_loss of the run's top 3), so the PB analysis is not biased by picking on PB-Valid.

  pb     Which PoseBusters checks SEAL changes: per-check pass rate (from test_metrics.csv) and the raw
         values behind each check (from evaluation/posthoc/pb_full_report.py output in --pb_dir).
  hedge  Hedge gamma sweep: rank-1 metrics next to what the Hedge probe did (first-place rate per head,
         mean ranking accuracy c_k, final pose weights, effective number of heads).

  python -u evaluation/posthoc/qm9_analysis_tables.py pb --runs 274919 281312 --pb_dir outputs/<pb jobid> --out_dir outputs/<jobid>
  python -u evaluation/posthoc/qm9_analysis_tables.py hedge --runs 281312 281308 --out_dir outputs/<jobid>
"""

import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

# test_metrics.csv column, label, scale (x100 for rates)
METRICS = [
    ("frac_valid_mols", "Valid", 100), ("pb_valid", "PB-Valid", 100),
    ("med_energy_gain", "dE_relax", 1), ("med_rmsd", "RMSD", 1),  # GFN2-xTB (slurm/posthoc/xtb_relax.sh)
    ("atom_stable_std", "Atom", 100), ("mol_stable_std", "Mol", 100), ("valid_connected", "2D Valid", 100),
    ("bond_length_w1", "Bond W1", 1), ("bond_angle_w1", "Angle W1", 1), ("dihedral_w1", "Dihedral W1", 1),
]
# PoseBusters checks in the order PB-Valid applies them (structure first, then 3D).
PB_CHECKS = [
    "mol_pred_loaded", "sanitization", "inchi_convertible", "all_atoms_connected",
    "bond_lengths", "bond_angles", "internal_steric_clash", "aromatic_ring_flatness",
    "non-aromatic_ring_non-flatness", "double_bond_flatness", "internal_energy",
]


def load_config(run):
    return yaml.safe_load(open(Path("outputs") / str(run) / "config.yaml"))


def run_label(run):
    """Short setting name read from the run's config, e.g. 'shared Hedge gamma=0.5'."""
    s = load_config(run)["mol_fm"].get("seal_config") or {}
    if s.get("type") not in ("dynamic", "static"):
        return "baseline"
    if s.get("loss_head_mode") != "multihead":
        return f"single ({s.get('delta_combine')})"
    if list(s.get("multihead_head_order") or []) == ["clash"]:
        return "clash only"
    weighting = "Const" if str(s.get("conf_mode")) in ("off", "False") else f"Hedge gamma={s.get('conf_hedge_gamma')}"
    return f"{s.get('trunk_mode')} {weighting}"


def rank1(run):
    d = pd.read_csv(Path("outputs") / str(run) / "test_metrics.csv")
    return d[d["rank"] == 1].iloc[0]


def metric_row(run):
    r = rank1(run)
    row = {"run": run, "setting": run_label(run), "checkpoint": r["checkpoint"]}
    for col, label, scale in METRICS:
        # NaN until the run's xTB jobs have added their columns
        row[label] = r.get(col, np.nan) * scale
        row[f"{label} ci95"] = r.get(f"{col}_ci95", np.nan) * scale
    return row


def fmt(df, cols):
    """Print-only: 'mean±ci' strings for the columns that have a ci95 partner."""
    out = df[["run", "setting"]].copy()
    for c in cols:
        if f"{c} ci95" in df:
            out[c] = [f"{m:.3f}±{e:.3f}" for m, e in zip(df[c], df[f"{c} ci95"])]
        else:
            out[c] = df[c].map(lambda v: f"{v:.3f}" if isinstance(v, float) else v)
    return out.to_string(index=False)


# ---------------------------------------------------------------- pb

def raw_summary(full):
    """Raw values behind each PB check: median and the bad tail (p95, or p5 when low is bad)."""
    bond_dev = np.maximum(1 - full["shortest_bond_relative_length"], full["longest_bond_relative_length"] - 1)
    angle_dev = (full["most_extreme_relative_angle"] - 1).abs()
    # name, values, which tail is bad, PB threshold (for reference)
    items = [
        ("bond rel. dev.", bond_dev, "high", 0.25),
        ("angle rel. dev.", angle_dev, "high", 0.25),
        ("min non-cov rel. dist.", full["shortest_noncovalent_relative_distance"], "low", 0.70),
        ("clashes/mol", full["number_clashes"], "high", 0),
        ("aromatic ring off-plane (A)", full["aromatic_ring_maximum_distance_from_plane"], "high", 0.25),
        ("non-arom. ring off-plane (A)", full["non-aromatic_ring_maximum_distance_from_plane"], "low", 0.05),
        ("double bond off-plane (A)", full["double_bond_maximum_distance_from_plane"], "high", 0.25),
        ("energy ratio", full["energy_ratio"], "high", 100.0),
    ]
    row = {}
    for name, v, bad, _ in items:
        v = pd.to_numeric(v, errors="coerce").dropna()
        row[f"{name} median"] = v.median()
        row[f"{name} {'p95' if bad == 'high' else 'p5'}"] = v.quantile(0.95 if bad == "high" else 0.05)
        row[f"{name} n"] = len(v)
    return row


def pb_tables(runs, pb_dir, out_dir):
    pass_rows, raw_rows = [], []
    for run in runs:
        r = rank1(run)
        full = pd.read_csv(Path(pb_dir) / f"pb_full_{run}.csv")
        p = {"run": run, "setting": run_label(run), "n_test": 5000, "n_recomputed": len(full)}
        for c in PB_CHECKS + ["valid"]:
            p[f"{c} pass%"] = r[f"pb_{c}"] * 100
            p[f"{c} fail%"] = 100 - r[f"pb_{c}"] * 100
        # Recomputed from the SDF, to check it matches the eval (molecules dropped at writing are missing).
        all_pass = full[PB_CHECKS].astype(bool).all(axis=1)
        p["valid pass% (recomputed)"] = all_pass.mean() * 100
        pass_rows.append(p)
        raw_rows.append({"run": run, "setting": run_label(run), **raw_summary(full)})

    pass_df, raw_df = pd.DataFrame(pass_rows), pd.DataFrame(raw_rows)
    pass_df.to_csv(out_dir / "results_pb_pass.csv", index=False)
    raw_df.to_csv(out_dir / "results_pb_raw.csv", index=False)

    with pd.option_context("display.width", 250, "display.max_columns", 100):
        print("\n# Fail rate per PB check (%, rank-1 checkpoint, 5000 molecules)")
        print(pass_df[["run", "setting"] + [f"{c} fail%" for c in PB_CHECKS + ["valid"]]]
              .rename(columns=lambda c: c.replace(" fail%", "")).round(2).to_string(index=False))
        print("\n# PB-Valid: eval vs recomputed from SDF")
        print(pass_df[["run", "setting", "valid pass%", "valid pass% (recomputed)", "n_recomputed"]].round(2).to_string(index=False))
        print("\n# Raw values behind each check (median / bad tail)")
        print(raw_df[[c for c in raw_df.columns if not c.endswith(" n")]].round(4).T.to_string())


# ---------------------------------------------------------------- hedge

def hedge_stats(run):
    """First-place rate, mean c_k and final pose weight per head from conf_probe.csv (Const: uniform)."""
    s = load_config(run)["mol_fm"]["seal_config"]
    heads = list(s["multihead_head_order"])
    probe = Path("outputs") / str(run) / "conf_probe.csv"
    row = {}
    if probe.exists():
        d = pd.read_csv(probe)
        c = d[[f"conf_c_{h}" for h in heads]].to_numpy()
        first = c.argmax(axis=1)
        w = d[[f"conf_pose_w_{h}" for h in heads]].iloc[-1].to_numpy()
        for i, h in enumerate(heads):
            row[f"first% {h}"] = (first == i).mean() * 100
            row[f"c {h}"] = c[:, i].mean()
            row[f"w {h}"] = w[i]
        row["probes"] = len(d)
    else:
        w = np.asarray(s["multihead_pose_head_weights"], dtype=float)
        for i, h in enumerate(heads):
            row[f"w {h}"] = w[i]
    w = w / w.sum()
    # exp(entropy): K for uniform weights, 1 when one head takes all the weight.
    row["effective heads"] = math.exp(-sum(x * math.log(x) for x in w if x > 0))
    return row


def hedge_tables(runs, out_dir):
    rows = [{**metric_row(run), **hedge_stats(run)} for run in runs]
    df = pd.DataFrame(rows)
    df.insert(1, "trunk", [load_config(r)["mol_fm"]["seal_config"].get("trunk_mode") for r in runs])
    df = df.sort_values(["trunk", "setting"], kind="stable")
    df.to_csv(out_dir / "results_hedge.csv", index=False)

    labels = [m[1] for m in METRICS]
    hedge_cols = [c for c in df.columns if c.startswith(("first%", "c ", "w ")) or c == "effective heads"]
    with pd.option_context("display.width", 250, "display.max_columns", 100):
        for trunk, part in df.groupby("trunk", sort=False):
            print(f"\n# {trunk}: rank-1 metrics")
            print(fmt(part, labels))
            print(f"\n# {trunk}: Hedge probe (first-place %, mean c_k, final pose weight)")
            print(part[["run", "setting"] + hedge_cols].round(3).to_string(index=False))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("mode", choices=["pb", "hedge"])
    p.add_argument("--runs", nargs="+", required=True)
    p.add_argument("--pb_dir", type=Path, help="pb mode: folder with pb_full_<run>.csv")
    p.add_argument("--out_dir", type=Path, required=True)
    args = p.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    with open(args.out_dir / "config.yml", "w") as f:
        what = ("SEAL vs baseline per PoseBusters check (pass rate + raw values)" if args.mode == "pb"
                else "Hedge gamma sweep: metrics vs Hedge probe weights")
        f.write(f"# QM9 analysis ({args.mode}): {what}, rank-1 checkpoint\n")
        yaml.safe_dump({"mode": args.mode, "runs": {int(r): run_label(r) for r in args.runs},
                        "pb_dir": str(args.pb_dir) if args.pb_dir else None}, f, sort_keys=False)

    if args.mode == "pb":
        if args.pb_dir is None:
            p.error("pb mode needs --pb_dir")
        pb_tables(args.runs, args.pb_dir, args.out_dir)
    else:
        hedge_tables(args.runs, args.out_dir)


if __name__ == "__main__":
    main()
