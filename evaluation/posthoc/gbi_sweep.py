#!/usr/bin/env python3
"""Small GBI hyperparameter sweep on one shared set of samples.

Every setting starts from the same priors, so ``before.sdf`` is one sample set
and each ``<tag>.sdf`` is the same molecules after that setting's update.
Records are titled by molecule index for paired scoring with
``gbi_eval.py score``.

pos     sample once, then run coordinate GBI for every eps. Snapshots are taken
        at each count in --iters_list from one run of max(--iters_list) steps.
weight  for every (scope, eta), adapt weights per batch from W0. Snapshots are
        the iterates W_i for i in --iters_list.

Writes <out_dir>/before.sdf, <out_dir>/<tag>.sdf, <out_dir>/sweep.json.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List

import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "tasknet"))

from flowmol.analysis.gbi import (
    TRAIN_SCOPES,
    build_debug_model,
    gbi_step_positions,
    graph_from_prior,
    integrate_graph,
    load_loss_net_weights,
    load_model,
    molecule_energy,
    molecules_from_snapshot,
    optimize_batch_weights,
    restore_state,
    sample_prior_graph,
    snapshot_molecules,
    snapshot_state,
    write_sdf,
)


def _floats(text: str) -> List[float]:
    return [float(x) for x in text.split(",") if x.strip()]


def _ints(text: str) -> List[int]:
    return [int(x) for x in text.split(",") if x.strip()]


def _batches(model, n_mols: int, batch_size: int) -> List[torch.Tensor]:
    batches = []
    remaining = n_mols
    while remaining > 0:
        batch = min(remaining, batch_size)
        batches.append(model.sample_n_atoms(batch).cpu())
        remaining -= batch
    return batches


def _write(model, snaps: List[dict], path: Path) -> int:
    mols = []
    for snap in snaps:
        mols.extend(molecules_from_snapshot(model, snap))
    return write_sdf(mols, path, name_by_index=True)


def _mean(chunks: List[torch.Tensor]) -> float:
    return float(torch.cat([c.detach().cpu() for c in chunks]).mean())


def sweep_pos(model, args, batches, device) -> Dict[str, dict]:
    iters_list = sorted(set(args.iters_list))
    max_iters = iters_list[-1]
    sampled = []
    before_snaps = []
    before_energy = []
    with torch.no_grad():
        for n_atoms in batches:
            prior = sample_prior_graph(model, n_atoms, device)
            g, node_batch_idx, upper_edge_mask = graph_from_prior(prior, device)
            g = integrate_graph(
                model, g, node_batch_idx, upper_edge_mask, args.n_timesteps,
                stochasticity=args.stochasticity,
                high_confidence_threshold=args.hc_thresh,
            )
            positions = g.ndata["x_1"].detach().clone()
            sampled.append((g, positions))
            before_snaps.append(snapshot_molecules(g))
            before_energy.append(molecule_energy(model, g, positions))
    n = _write(model, before_snaps, Path(args.out_dir) / "before.sdf")
    print(f"[pos] before.sdf {n} molecules  energy={_mean(before_energy):.6f}", flush=True)

    results = {}
    for eps in args.eps_list:
        start = time.time()
        snaps = {k: [] for k in iters_list}
        energies = {k: [] for k in iters_list}
        accepts = {k: 0 for k in iters_list}
        for g, positions0 in sampled:
            positions = positions0.clone()
            n_accept = 0
            for step in range(1, max_iters + 1):
                positions, info = gbi_step_positions(
                    model, g, positions, eps=eps,
                    line_search=not args.no_line_search,
                    line_search_max_tries=args.line_search_max_tries,
                    line_search_shrink=args.line_search_shrink,
                )
                n_accept += info["n_accept"]
                if step in snaps:
                    snaps[step].append(snapshot_molecules(g, positions))
                    energies[step].append(info["energy_after"])
                    accepts[step] += n_accept
        wall = time.time() - start
        for k in iters_list:
            tag = f"pos_eps{eps:g}_it{k}"
            n = _write(model, snaps[k], Path(args.out_dir) / f"{tag}.sdf")
            results[tag] = {
                "mode": "pos", "eps": eps, "num_iters": k,
                "energy_before": _mean(before_energy),
                "energy_after": _mean(energies[k]),
                "accept_rate": accepts[k] / max(1, k * args.n_mols),
                "n_written": n,
                "wall_sec_all_iters": wall,
            }
            print(f"[pos] {tag}: energy {results[tag]['energy_before']:.6f} -> "
                  f"{results[tag]['energy_after']:.6f}  accept={results[tag]['accept_rate']:.2f}",
                  flush=True)
    return results


def sweep_weight(model, args, batches, device) -> Dict[str, dict]:
    iters_list = sorted(set(args.iters_list))
    max_iters = iters_list[-1]
    base_state = snapshot_state(model)
    results = {}
    wrote_before = False
    for scope in args.scopes:
        for eta in args.eta_list:
            torch.manual_seed(args.seed)
            start = time.time()
            snaps = {k: [] for k in iters_list}
            energies = {k: [] for k in [0] + iters_list}
            before_snaps = []
            grad_norms = []
            deltas = []
            for n_atoms in batches:
                report = optimize_batch_weights(
                    model, n_atoms,
                    base_state=base_state, scope=scope, num_iters=max_iters,
                    eta=eta, alpha=args.alpha, n_timesteps=args.n_timesteps,
                    device=device, stochasticity=args.stochasticity,
                    high_confidence_threshold=args.hc_thresh,
                    grad_last_k=args.grad_last_k, return_iterates=True,
                )
                before_snaps.append(report["before"])
                energies[0].append(report["energies"][0])
                for k in iters_list:
                    snaps[k].append(report["iterates"][k])
                    energies[k].append(report["energies"][k])
                grad_norms.append(report["grad_norm"])
                deltas.append(report["exit_delta"])
            restore_state(model, base_state)
            wall = time.time() - start
            if not wrote_before:
                n = _write(model, before_snaps, Path(args.out_dir) / "before.sdf")
                print(f"[weight] before.sdf {n} molecules  energy={_mean(energies[0]):.6f}", flush=True)
                wrote_before = True
            for k in iters_list:
                tag = f"weight_{scope}_eta{eta:g}_it{k}"
                n = _write(model, snaps[k], Path(args.out_dir) / f"{tag}.sdf")
                results[tag] = {
                    "mode": "weight", "train_scope": scope, "eta": eta, "iter": k,
                    "alpha": args.alpha, "grad_last_k": args.grad_last_k,
                    "energy_before": _mean(energies[0]),
                    "energy_after": _mean(energies[k]),
                    "grad_norm_last_mean": sum(grad_norms) / len(grad_norms),
                    "max_weight_delta": max(deltas),
                    "n_written": n,
                    "wall_sec_all_iters": wall,
                }
                print(f"[weight] {tag}: energy {results[tag]['energy_before']:.6f} -> "
                      f"{results[tag]['energy_after']:.6f}  dW={max(deltas):.2e}", flush=True)
    return results


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--mode", required=True, choices=("pos", "weight"))
    p.add_argument("--checkpoint", default=None)
    p.add_argument("--loss_checkpoint", default=None,
                   help="Take loss_net weights from this checkpoint instead of --checkpoint")
    p.add_argument("--out_dir", required=True)
    p.add_argument("--n_mols", type=int, default=128)
    p.add_argument("--batch_size", type=int, default=None, help="Default: pos 64, weight 12")
    p.add_argument("--n_timesteps", type=int, default=250)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--stochasticity", type=float, default=None)
    p.add_argument("--hc_thresh", type=float, default=None)
    p.add_argument("--iters_list", type=_ints, default=None,
                   help="Snapshot iteration counts. Default: pos 5,20  weight 2,5")
    # pos
    p.add_argument("--eps_list", type=_floats, default=_floats("1,3,10,30,100,300"))
    p.add_argument("--no_line_search", action="store_true")
    p.add_argument("--line_search_max_tries", type=int, default=8)
    p.add_argument("--line_search_shrink", type=float, default=0.5)
    # weight
    p.add_argument("--scopes", type=lambda s: s.split(","), default=["last_layer"])
    p.add_argument("--eta_list", type=_floats, default=_floats("1e-3,1e-2,1e-1,1"))
    p.add_argument("--alpha", type=float, default=1e-3)
    p.add_argument("--grad_last_k", type=int, default=1)
    p.add_argument("--device", default="cuda", choices=("cuda", "cpu"))
    p.add_argument("--debug", action="store_true", help="Tiny random model, 4 steps")
    args = p.parse_args()
    if args.batch_size is None:
        args.batch_size = 64 if args.mode == "pos" else 12
    if args.iters_list is None:
        args.iters_list = [5, 20] if args.mode == "pos" else [2, 5]
    if min(args.iters_list) < 1:
        raise SystemExit("--iters_list entries must be >= 1")
    bad = [s for s in args.scopes if s not in TRAIN_SCOPES]
    if bad:
        raise SystemExit(f"Unknown scopes {bad}; expected {TRAIN_SCOPES}")
    return args


def main():
    args = parse_args()
    device = torch.device(args.device)
    if args.debug:
        model = build_debug_model(device)
        args.n_timesteps = 4
    else:
        if not args.checkpoint:
            raise SystemExit("Pass --checkpoint or --debug.")
        model = load_model(args.checkpoint, None, device)
        if args.loss_checkpoint:
            load_loss_net_weights(model, args.loss_checkpoint)
    Path(args.out_dir).mkdir(parents=True, exist_ok=True)

    torch.manual_seed(args.seed)
    if args.debug:
        sizes = torch.tensor([5, 6], dtype=torch.long)
        batches = [sizes[: min(len(sizes), args.batch_size)] for _ in range(max(1, args.n_mols // 2))]
        args.n_mols = sum(len(b) for b in batches)
    else:
        batches = _batches(model, args.n_mols, args.batch_size)
    torch.manual_seed(args.seed)

    if args.mode == "pos":
        results = sweep_pos(model, args, batches, device)
    else:
        results = sweep_weight(model, args, batches, device)

    payload = {
        "checkpoint": args.checkpoint,
        "loss_checkpoint": args.loss_checkpoint or args.checkpoint,
        "mode": args.mode,
        "n_mols": args.n_mols,
        "batch_size": args.batch_size,
        "n_timesteps": args.n_timesteps,
        "seed": args.seed,
        "settings": results,
    }
    out = Path(args.out_dir) / "sweep.json"
    out.write_text(json.dumps(payload, indent=2))
    print(f"Wrote {out}", flush=True)


if __name__ == "__main__":
    main()
