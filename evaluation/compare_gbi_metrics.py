#!/usr/bin/env python3
"""Side-by-side metrics before and after GBI.

Reads the aggregate files written by eval_metrics_cpu.sbatch and
eval_xtb_rmsd_agg.sbatch under <eval_dir>/before and <eval_dir>/after
(see submit_gbi_eval.sh) and prints mean +/- 95% CI and the change.

Usage:
    python evaluation/compare_gbi_metrics.py <eval_dir> [--all] [--out table.txt]
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, Optional

KEY_METRICS = (
    "n_mols_in_sdf",
    "frac_atoms_stable",
    "frac_mols_stable_valence",
    "frac_valid_mols",
    "frac_valid_mols_of_requested",
    "frac_connected",
    "pb_valid",
    "pb_bond_lengths",
    "pb_bond_angles",
    "pb_internal_steric_clash",
    "pb_internal_energy",
    "energy_js_div",
    "avg_energy_gain",
    "med_energy_gain",
    "avg_rmsd",
    "med_rmsd",
    "avg_mmff_drop",
    "med_mmff_drop",
)


def read_aggregate(path: Path) -> Dict[str, float]:
    """Parse ``key: value`` lines up to the per-repeat section."""
    values: Dict[str, float] = {}
    for line in path.read_text().splitlines():
        if line.startswith("# per-repeat"):
            break
        key, sep, raw = line.partition(":")
        if not sep:
            continue
        try:
            values[key.strip()] = float(raw.strip())
        except ValueError:
            continue
    return values


def load_side(side_dir: Path) -> Dict[str, float]:
    values: Dict[str, float] = {}
    for pattern in ("*_flowmol_metrics.txt", "*_xtb_rmsd_metrics.txt"):
        for path in sorted(side_dir.glob(pattern)):
            values.update(read_aggregate(path))
    return values


def _fmt(mean: Optional[float], ci: Optional[float]) -> str:
    if mean is None:
        return "-"
    if ci is None:
        return f"{mean:.4f}"
    return f"{mean:.4f} ± {ci:.4f}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("eval_dir", type=Path)
    parser.add_argument("--all", action="store_true", help="Show every metric, not only the key ones")
    parser.add_argument("--out", type=Path, default=None, help="Also write the table here")
    args = parser.parse_args()

    before = load_side(args.eval_dir / "before")
    after = load_side(args.eval_dir / "after")
    if not before or not after:
        raise SystemExit(
            f"Missing aggregate metrics under {args.eval_dir}/before or /after "
            "(metric jobs not finished?)"
        )

    if args.all:
        keys = sorted(k for k in set(before) | set(after) if not k.endswith("_ci95"))
    else:
        keys = [k for k in KEY_METRICS if k in before or k in after]

    rows = [("metric", "before", "after", "after - before")]
    for key in keys:
        b, a = before.get(key), after.get(key)
        delta = f"{a - b:+.4f}" if a is not None and b is not None else "-"
        rows.append((
            key,
            _fmt(b, before.get(f"{key}_ci95")),
            _fmt(a, after.get(f"{key}_ci95")),
            delta,
        ))

    widths = [max(len(row[i]) for row in rows) for i in range(4)]
    lines = ["  ".join(cell.ljust(widths[i]) for i, cell in enumerate(row)) for row in rows]
    lines.insert(1, "  ".join("-" * w for w in widths))
    config = args.eval_dir / "gbi_config.txt"
    header = [f"eval_dir: {args.eval_dir}"]
    if config.exists():
        header.append(config.read_text().strip())
    text = "\n".join(header + [""] + lines) + "\n"
    print(text, end="")
    if args.out:
        args.out.write_text(text)


if __name__ == "__main__":
    main()
