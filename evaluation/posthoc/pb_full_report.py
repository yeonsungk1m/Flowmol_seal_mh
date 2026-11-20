"""PoseBusters full report (raw values, not only pass/fail) on one run's saved samples.

Reads outputs/<run>/data/<stem>.sdf (the 5000 molecules written by slurm/qm9/evaluate.sh) and runs
PoseBusters with the same 'mol' config as evaluation/test.py, with full_report=True. One row per
molecule: the 11 pass/fail checks plus the raw values behind them (bond/angle relative deviation,
shortest non-covalent relative distance, distance from plane, energy ratio, ...).

  python -u evaluation/posthoc/pb_full_report.py --run 274919 --out outputs/<jobid>/pb_full_274919.csv
"""

import argparse
import os
import sys
from pathlib import Path

import pandas as pd
import posebusters as pb
from rdkit import Chem, RDLogger
from tqdm import tqdm

RDLogger.DisableLog("rdApp.*")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", required=True, help="training job id under outputs/")
    p.add_argument("--stem", default="best_5k", help="data/<stem>.sdf (best_5k = rank-1 checkpoint)")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 1)))
    p.add_argument("--chunk", type=int, default=100, help="molecules per PoseBusters call")
    return p.parse_args()


def main():
    args = parse_args()
    sdf = Path("outputs") / args.run / "data" / f"{args.stem}.sdf"
    # Same loading as PoseBusters' own 'mol' config: no sanitization, keep H.
    mols = list(Chem.SDMolSupplier(str(sdf), removeHs=False, sanitize=False))
    n_unreadable = sum(m is None for m in mols)
    mols = [m for m in mols if m is not None]
    print(f"{sdf}: {len(mols)} molecules ({n_unreadable} unreadable, skipped), workers={args.workers}")

    buster = pb.PoseBusters(config="mol", max_workers=args.workers)
    frames = []
    interactive = sys.stdout.isatty()
    with tqdm(total=len(mols), unit="mol", file=sys.stdout, mininterval=0.1 if interactive else 30) as bar:
        for start in range(0, len(mols), args.chunk):
            chunk = mols[start:start + args.chunk]
            df = buster.bust(chunk, None, None, full_report=True).reset_index(drop=True)
            df.insert(0, "mol_idx", range(start, start + len(chunk)))
            frames.append(df)
            bar.update(len(chunk))

    out = pd.concat(frames, ignore_index=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False)
    print(f"Wrote {args.out} ({len(out)} rows)")


if __name__ == "__main__":
    main()
