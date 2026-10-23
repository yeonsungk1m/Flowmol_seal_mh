#!/usr/bin/env python3
"""GBI weight update: adapt FlowMol task weights with a frozen loss-net.

Per batch the vector-field weights are restored to W0, then SGD minimizes

    mean(E) + alpha * ||W - W0||^2

``--train_scope`` chooses the trainable subset:

  last_layer            coordinate head node_position_updaters[-1]
  last_stage_plus_head  last conv stage, that head, and the paired edge updater
  full                  all vector_field parameters

The loss-net is frozen. Each batch starts from W0 again.

``--before_sdf`` is the batch sampled with W0. ``--after_sdf`` is the same prior
re-sampled with the adapted weights: the last iterate (``--after_select last``)
or, per molecule, the lowest-energy iterate (``--after_select best``).

``--grad_last_k`` backpropagates through the last k integration steps only.
With the linear x schedule the last Euler step returns the network's final
endpoint prediction, so k=1 is the gradient of that single forward pass.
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
    TRAIN_SCOPES,
    build_debug_model,
    load_model,
    molecules_from_snapshot,
    optimize_batch_weights,
    restore_state,
    snapshot_state,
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


def _print_summary(energies: torch.Tensor, best: torch.Tensor) -> None:
    means = energies.mean(dim=1)
    print("\n=== Weight-opt iteration means (energy) ===", flush=True)
    for index, value in enumerate(means.tolist()):
        label = "Initial" if index == 0 else f"Iter {index}"
        print(f"{label}: energy={value:.6f}", flush=True)
    print(f"Best-energy selection: energy={float(best.mean()):.6f}", flush=True)


def run(args) -> dict:
    device = _device(args.device)
    if args.debug:
        print(f"[debug] building a tiny random FlowMol  scope={args.train_scope}", flush=True)
        model = build_debug_model(device)
        n_timesteps = args.n_timesteps or 4
        batches = [torch.tensor([5, 6], dtype=torch.long) for _ in range(2)]
    else:
        model = load_model(args.checkpoint, args.model_dir, device)
        n_timesteps = args.n_timesteps or int(model.default_n_timesteps)
        remaining = args.n_mols
        batches = []
        while remaining > 0:
            batch = min(remaining, args.batch_size)
            batches.append(model.sample_n_atoms(batch).cpu())
            remaining -= batch

    base_state = snapshot_state(model)
    loss_before = {
        name: param.detach().cpu().clone()
        for name, param in model.loss_net.named_parameters()
    }
    print(
        f"[info] weight-opt scope={args.train_scope} iter={args.iter} "
        f"eta={args.eta} alpha={args.alpha} timesteps={n_timesteps} "
        f"grad_last_k={args.grad_last_k} after_select={args.after_select} "
        f"stochasticity={args.stochasticity} hc_thresh={args.hc_thresh} device={device}",
        flush=True,
    )

    save_mols = bool(args.before_sdf or args.after_sdf)
    after_key = "after_last" if args.after_select == "last" else "after_best"
    mols_before = []
    mols_after = []
    chunks = []
    best_chunks = []
    reports = []
    n_mols = 0
    for batch_idx, n_atoms in enumerate(batches):
        if args.max_batches is not None and batch_idx >= args.max_batches:
            break
        report = optimize_batch_weights(
            model,
            n_atoms,
            base_state=base_state,
            scope=args.train_scope,
            num_iters=args.iter,
            eta=args.eta,
            alpha=args.alpha,
            n_timesteps=n_timesteps,
            device=device,
            stochasticity=args.stochasticity,
            high_confidence_threshold=args.hc_thresh,
            grad_last_k=args.grad_last_k,
        )
        chunks.append(report["energies"].cpu())
        best_chunks.append(report["best_energy"].cpu())
        if save_mols:
            mols_before.extend(molecules_from_snapshot(model, report["before"]))
            mols_after.extend(molecules_from_snapshot(model, report[after_key]))
        for key in ("before", "after_last", "after_best"):
            report.pop(key)
        reports.append(report)
        n_mols += int(report["energies"].shape[1])
        print(
            f"[batch {batch_idx}] molecules={int(report['energies'].shape[1])} "
            f"trainable={report['n_trainable']} grad_norm={report['grad_norm']:.3e} "
            f"weight_delta={report['exit_delta']:.3e} molecules_done={n_mols}",
            flush=True,
        )

    restore_state(model, base_state)
    for path, mols in ((args.before_sdf, mols_before), (args.after_sdf, mols_after)):
        if path:
            n_written = write_sdf(mols, Path(path))
            print(f"Wrote {path} ({n_written} of {len(mols)} molecules)", flush=True)

    energies = stack_batch_energies(chunks)
    best = torch.cat(best_chunks, dim=0)
    means = energies.mean(dim=1)
    iterations = {}
    for index, value in enumerate(means.tolist()):
        key = "initial" if index == 0 else f"iter_{index}"
        iterations[key] = {"energy": float(value)}

    payload = {
        "method": "gbi_weight_opt",
        "update": "task_weights",
        "num_samples": n_mols,
        "num_iters": int(args.iter),
        "weight_opt_config": {
            "train_scope": args.train_scope,
            "iter": int(args.iter),
            "eta": float(args.eta),
            "alpha": float(args.alpha),
            "objective": "mean(E) + alpha * ||W - W0||^2",
            "n_timesteps": int(n_timesteps),
            "n_trainable": int(reports[0]["n_trainable"]),
            "grad_last_k": args.grad_last_k,
            "after_select": args.after_select,
            "batch_size": int(args.batch_size),
            "stochasticity": args.stochasticity,
            "hc_thresh": args.hc_thresh,
        },
        "iterations": iterations,
        "best_energy_selection": {"energy": float(best.mean())},
    }
    if args.output_json:
        write_iteration_json(Path(args.output_json), payload)
        print(f"Wrote {args.output_json}", flush=True)
    _print_summary(energies, best)

    if args.debug:
        if reports[0]["entry_delta"] != 0.0:
            raise RuntimeError("First batch did not start from W0.")
        if reports[0]["grad_norm"] <= 0.0:
            raise RuntimeError(
                f"Trainable scope {args.train_scope!r} received no energy gradient."
            )
        if reports[0]["exit_delta"] <= 0.0:
            raise RuntimeError("SGD step did not change task weights.")
        if len(reports) > 1 and reports[1]["entry_delta"] != 0.0:
            raise RuntimeError("Second batch was not reset to W0.")
        for name, param in model.loss_net.named_parameters():
            if not torch.equal(param.detach().cpu(), loss_before[name]):
                raise RuntimeError(f"Loss-net parameter changed: {name}")
        if float(best.mean()) - float(means[0]) > 1e-4:
            raise RuntimeError("Best-energy selection is worse than the initial energy.")
        print(
            f"[debug] PASS weight update  scope={args.train_scope} "
            f"grad_norm={reports[0]['grad_norm']:.3e} "
            f"delta_W={reports[0]['exit_delta']:.3e} "
            f"reset_ok={reports[-1]['entry_delta'] == 0.0}",
            flush=True,
        )
    return payload


def parse_args():
    parser = argparse.ArgumentParser(description="FlowMol GBI task-weight update")
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--model_dir", default=None)
    parser.add_argument("--output_json", default=None)
    parser.add_argument("--before_sdf", default=None, help="SDF of the samples from W0")
    parser.add_argument("--after_sdf", default=None, help="SDF of the same priors after adaptation")
    parser.add_argument("--after_select", default="last", choices=("last", "best"),
                        help="last: final iterate; best: lowest-energy iterate per molecule")
    parser.add_argument("--grad_last_k", type=int, default=None,
                        help="Backprop through the last k integration steps only (default: all)")
    parser.add_argument("--n_mols", type=int, default=4)
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--n_timesteps", type=int, default=None)
    parser.add_argument("--iter", type=int, default=2, help="SGD steps per batch")
    parser.add_argument("--eta", type=float, default=1e-4, help="SGD learning rate")
    parser.add_argument("--alpha", type=float, default=1e-3, help="||W-W0||^2 weight")
    parser.add_argument("--train_scope", default="last_layer", choices=TRAIN_SCOPES)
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
