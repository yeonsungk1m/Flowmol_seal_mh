#!/usr/bin/env python3
"""GBI pose update: refine generated coordinates with the frozen loss-net.

After FlowMol samples a molecule, atom types, charges, and bonds stay fixed.
Coordinates y are updated by the energy gradient:

    y <- y - eps * grad_y sum(E)

Line search (default) keeps a step only when that molecule's energy decreases.

``--before_sdf`` / ``--after_sdf`` write the same molecules before and after
the update, in the format ``test.py`` writes, for the regular metric jobs.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "tasknet"))

from flowmol.analysis.gbi import (
    build_debug_model,
    load_model,
    molecules_from_snapshot,
    run_position_gbi,
    stack_batch_energies,
    write_iteration_json,
    write_sdf,
)


def _device(name: str) -> torch.device:
    if name == "cpu":
        return torch.device("cpu")
    if name == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is not available.")
        return torch.device("cuda")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _print_summary(energies: torch.Tensor, n_accept, coord_rms: float, line_search: bool) -> None:
    means = energies.mean(dim=1)
    print("\n=== GBI coordinate update (mean energy) ===", flush=True)
    for index, value in enumerate(means.tolist()):
        label = "Initial" if index == 0 else f"Iter {index}"
        extra = ""
        if index > 0 and line_search:
            extra = f"  accept={n_accept[index - 1]}"
        print(f"{label}: energy={value:.6f}{extra}", flush=True)
    print(f"Coordinate RMS vs initial: {coord_rms:.6f}", flush=True)


def run(args) -> dict:
    device = _device(args.device)
    if args.debug:
        print("[debug] building a tiny random FlowMol", flush=True)
        model = build_debug_model(device)
        n_atoms = torch.tensor([5, 6], dtype=torch.long)
        batches = [n_atoms]
        n_timesteps = args.n_timesteps or 4
        num_iters = args.num_iters
    else:
        model = load_model(args.checkpoint, args.model_dir, device)
        n_timesteps = args.n_timesteps or int(model.default_n_timesteps)
        num_iters = args.num_iters
        remaining = args.n_mols
        batches = []
        while remaining > 0:
            batch = min(remaining, args.batch_size)
            batches.append(model.sample_n_atoms(batch).cpu())
            remaining -= batch

    print(
        f"[info] pose GBI iters={num_iters} eps={args.eps} "
        f"line_search={not args.no_line_search} timesteps={n_timesteps} "
        f"stochasticity={args.stochasticity} hc_thresh={args.hc_thresh} device={device}",
        flush=True,
    )

    save_mols = bool(args.before_sdf or args.after_sdf)
    mols_before = []
    mols_after = []
    chunks = []
    accept_totals = [0 for _ in range(num_iters)]
    coord_sq = 0.0
    n_mols = 0
    for batch_idx, n_atoms in enumerate(batches):
        if args.max_batches is not None and batch_idx >= args.max_batches:
            break
        result = run_position_gbi(
            model,
            n_atoms,
            n_timesteps=n_timesteps,
            num_iters=num_iters,
            eps=args.eps,
            line_search=not args.no_line_search,
            line_search_max_tries=args.line_search_max_tries,
            line_search_shrink=args.line_search_shrink,
            stochasticity=args.stochasticity,
            high_confidence_threshold=args.hc_thresh,
            device=device,
        )
        chunks.append(result["energies"].cpu())
        batch_n = int(result["energies"].shape[1])
        n_mols += batch_n
        coord_sq += (result["coord_rms"] ** 2) * batch_n
        for step, count in enumerate(result["n_accept"]):
            accept_totals[step] += int(count)
        if save_mols:
            mols_before.extend(molecules_from_snapshot(model, result["before"]))
            mols_after.extend(molecules_from_snapshot(model, result["after"]))
        print(f"[batch {batch_idx}] molecules_done={n_mols}", flush=True)

    for path, mols in ((args.before_sdf, mols_before), (args.after_sdf, mols_after)):
        if path:
            n_written = write_sdf(mols, Path(path))
            print(f"Wrote {path} ({n_written} of {len(mols)} molecules)", flush=True)

    energies = stack_batch_energies(chunks)
    means = energies.mean(dim=1)
    iterations = {}
    for index, value in enumerate(means.tolist()):
        key = "initial" if index == 0 else f"iter_{index}"
        iterations[key] = {"energy": float(value)}
        if index > 0:
            iterations[key]["n_accept"] = int(accept_totals[index - 1])

    payload = {
        "method": "gbi_metrics",
        "update": "positions",
        "num_samples": n_mols,
        "num_iters": num_iters,
        "gbi_config": {
            "eps": float(args.eps),
            "line_search": not args.no_line_search,
            "line_search_accept": "energy",
            "line_search_max_tries": int(args.line_search_max_tries),
            "line_search_shrink": float(args.line_search_shrink),
            "n_timesteps": int(n_timesteps),
            "stochasticity": args.stochasticity,
            "hc_thresh": args.hc_thresh,
        },
        "iterations": iterations,
    }
    if args.output_json:
        write_iteration_json(Path(args.output_json), payload)
        print(f"Wrote {args.output_json}", flush=True)
    coord_rms = (coord_sq / max(n_mols, 1)) ** 0.5
    _print_summary(energies, accept_totals, coord_rms, not args.no_line_search)

    if args.debug:
        initial = float(means[0])
        final = float(means[-1])
        moved = bool((energies[-1] - energies[0]).abs().sum() > 0)
        if not moved or coord_rms <= 0.0:
            raise RuntimeError("Debug GBI left every coordinate unchanged.")
        if not args.no_line_search and final > initial + 1e-5:
            raise RuntimeError(
                f"Debug GBI energy rose from {initial:.6f} to {final:.6f} "
                "despite energy line search."
            )
        loss_grad = [p.grad for p in model.loss_net.parameters() if p.grad is not None]
        if any(g is not None and float(g.abs().sum()) > 0 for g in loss_grad):
            raise RuntimeError("Loss-net received gradients during pose GBI.")
        print(
            f"[debug] PASS pose update  energy {initial:.6f} -> {final:.6f}  "
            f"molecules={n_mols}",
            flush=True,
        )
    return payload


def parse_args():
    parser = argparse.ArgumentParser(description="FlowMol GBI coordinate update")
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--model_dir", default=None)
    parser.add_argument("--output_json", default=None)
    parser.add_argument("--before_sdf", default=None, help="SDF of the samples before GBI")
    parser.add_argument("--after_sdf", default=None, help="SDF of the same samples after GBI")
    parser.add_argument("--n_mols", type=int, default=8)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--n_timesteps", type=int, default=None)
    parser.add_argument("--num_iters", type=int, default=5)
    parser.add_argument("--eps", type=float, default=0.1, help="Coordinate step size")
    parser.add_argument("--no_line_search", action="store_true")
    parser.add_argument("--line_search_max_tries", type=int, default=8)
    parser.add_argument("--line_search_shrink", type=float, default=0.5)
    parser.add_argument("--stochasticity", type=float, default=None,
                        help="CTMC stochasticity. Default: the model's training value")
    parser.add_argument("--hc_thresh", type=float, default=None,
                        help="High-confidence threshold. Default: the model's training value")
    parser.add_argument("--max_batches", type=int, default=None)
    parser.add_argument("--device", default="auto", choices=("auto", "cuda", "cpu"))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--debug", action="store_true", help="Run on a tiny random model")
    return parser.parse_args()


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    if not args.debug and not args.checkpoint and not args.model_dir:
        raise SystemExit("Pass --checkpoint or --model_dir, or --debug.")
    run(args)


if __name__ == "__main__":
    main()
