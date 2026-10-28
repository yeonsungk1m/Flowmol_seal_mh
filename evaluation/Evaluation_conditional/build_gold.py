#!/usr/bin/env python3
"""Align Torsional Diffusion GT conformers onto the val 97 and test 91 graphs."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from common import gold_cache_path, prepare_config  # noqa: E402
from gold import build_torsion_gold, save_gold  # noqa: E402


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=HERE / "config.yaml")
    parser.add_argument("--torsion_mols", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.torsion_mols.is_file():
        raise SystemExit(f"Torsional Diffusion conformer file not found: {args.torsion_mols}")
    config = prepare_config(args.config, smoke=False)
    payload = build_torsion_gold(config, args.torsion_mols)
    output = args.output or gold_cache_path(config)
    save_gold(output, payload)
    print(
        f"wrote {output} molecules={payload['n_molecules']} "
        f"val={payload['n_val']} test={payload['n_test']} conformers={payload['n_conformers']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
