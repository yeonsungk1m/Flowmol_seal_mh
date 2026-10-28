#!/usr/bin/env python3
"""Generate conditional conformers for one checkpoint and save them.

Gold coordinates are not an input to sampling. The saved file is what
``analyze.py`` scores.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from common import (  # noqa: E402
    conformer_counts,
    generated_file,
    prepare_config,
    run_dir,
    run_spec,
)
from conditional_sampling import (  # noqa: E402
    build_shared_noise,
    load_checkpoint,
    noise_fingerprint,
    pack_molecules,
    sample_conformers,
)
from geom_dataset import graph_conditions, load_selected_molecules  # noqa: E402
from common import apply_molecule_limit  # noqa: E402


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=HERE / "config.yaml")
    parser.add_argument("--run", required=True, help="Name in config.runs.")
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def main() -> None:
    args = parse_args()
    config = apply_molecule_limit(prepare_config(args.config, smoke=args.smoke))
    spec = run_spec(config, args.run)
    checkpoint = Path(args.checkpoint or spec["checkpoint"])
    output = generated_file(config, args.run)
    if output.exists() and not args.overwrite:
        raise SystemExit(f"{output} already exists. Re-run with --overwrite.")
    device = resolve_device(str(config["sampling"].get("device", "auto")))
    records = load_selected_molecules(config, HERE.parents[1])
    counts = conformer_counts(records, config["selection"])
    graphs = graph_conditions(records)
    noises = build_shared_noise(
        graphs,
        counts,
        n_timesteps=int(config["sampling"]["n_timesteps"]),
        base_seed=int(config["selection"]["seed"]),
    )
    fingerprint = noise_fingerprint(noises)
    print(
        f"run={args.run} graphs={len(graphs)} conformers={sum(counts)} "
        f"steps={config['sampling']['n_timesteps']} noise={fingerprint}",
        flush=True,
    )
    model, _hyper = load_checkpoint(checkpoint, device)
    flat = sample_conformers(
        model,
        graphs,
        noises,
        n_timesteps=int(config["sampling"]["n_timesteps"]),
        conditioning_mode=str(config["sampling"]["conditioning_mode"]),
        batch_size=int(config["sampling"]["batch_size"]),
        device=device,
    )
    packed = pack_molecules(
        graphs,
        flat,
        checkpoint=str(checkpoint.resolve()),
        n_timesteps=int(config["sampling"]["n_timesteps"]),
        mode=str(config["sampling"]["conditioning_mode"]),
        fingerprint=fingerprint,
    )
    packed["run"] = args.run
    packed["seed"] = int(config["selection"]["seed"])
    packed["n_conformers_requested"] = [int(count) for count in counts]
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    torch.save(packed, temporary)
    temporary.replace(output)
    manifest = {
        "run": args.run,
        "checkpoint": str(checkpoint.resolve()),
        "n_molecules": len(graphs),
        "n_conformers": int(sum(counts)),
        "n_timesteps": int(config["sampling"]["n_timesteps"]),
        "seed": int(config["selection"]["seed"]),
        "noise_sha1": fingerprint,
        "conditioning_mode": config["sampling"]["conditioning_mode"],
        "generated": str(output),
    }
    manifest_path = run_dir(config, args.run) / "generated" / "manifest.json"
    with manifest_path.open("w") as handle:
        json.dump(manifest, handle, indent=2)
    print(f"wrote {output}", flush=True)


if __name__ == "__main__":
    main()
