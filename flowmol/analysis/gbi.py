"""Test-time GBI for FlowMol, following the 4D-Humans evaluation loop.

Two updates, both with the loss-net held fixed:

1. Pose update (``eval_gbi_metrics.py``). The generated coordinates ``y``
   (``x_1``) are stepped by the energy gradient,
   ``y <- y - eps * grad_y mean(E)``. Atom types, charges, and bonds stay
   fixed. A line search keeps a step only when that molecule's energy falls.

2. Weight update (``eval_gbi_weight_opt.py``). Task-network weights ``W``
   (``vector_field``) are adapted per batch and then reset to ``W0``.
   Objective: ``mean(E) + alpha * ||W - W0||^2``.

There is no SMPL module. The frozen counterpart of SMPL is the loss-net
together with the discrete molecular graph. ``--train_scope last_layer``
trains the coordinate head ``node_position_updaters[-1]``, which is the
module that writes ``y``.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import dgl
import torch
import torch.nn as nn

from flowmol.data_processing.utils import (
    build_edge_idxs,
    get_batch_idxs,
    get_upper_edge_mask,
)
from flowmol.models.margin_negatives import fake_atom_mask
from flowmol.models.multihead_energy import multihead_pose_energy

TRAIN_SCOPES = ("last_layer", "last_stage_plus_head", "full")


def freeze_loss_net(model) -> None:
    if model.loss_net is None:
        raise RuntimeError("Model has no loss_net.")
    for param in model.loss_net.parameters():
        param.requires_grad = False
    model.loss_net.eval()


def set_trainable_scope(model, scope: str) -> List[nn.Parameter]:
    """Enable grads on a vector-field subset. Loss-net stays frozen."""
    if scope not in TRAIN_SCOPES:
        raise ValueError(f"Unknown train_scope {scope!r}; expected {TRAIN_SCOPES}")

    for param in model.parameters():
        param.requires_grad = False
    freeze_loss_net(model)

    vector_field = model.vector_field
    params: List[nn.Parameter] = []

    def _enable(module: nn.Module) -> None:
        for param in module.parameters():
            param.requires_grad = True
            params.append(param)

    if scope == "last_layer":
        # Coordinate head: this is what writes y. Categorical output heads
        # do not affect y under a differentiable coordinate path.
        _enable(vector_field.node_position_updaters[-1])
    elif scope == "last_stage_plus_head":
        n_conv = int(vector_field.convs_per_update)
        if n_conv < 1 or len(vector_field.conv_layers) < n_conv:
            raise RuntimeError("vector_field has no last conv stage to train.")
        for conv in vector_field.conv_layers[-n_conv:]:
            _enable(conv)
        _enable(vector_field.node_position_updaters[-1])
        _enable(vector_field.edge_updaters[-1])
    else:
        for name, param in model.named_parameters():
            if name.startswith("vector_field."):
                param.requires_grad = True
                params.append(param)

    if not params:
        raise RuntimeError(f"No trainable parameters for scope={scope!r}")
    return params


def snapshot_state(model) -> Dict[str, torch.Tensor]:
    return {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}


def restore_state(model, state: Dict[str, torch.Tensor]) -> None:
    device = next(model.parameters()).device
    model.load_state_dict(
        {
            key: (value.to(device) if torch.is_tensor(value) else value)
            for key, value in state.items()
        }
    )


def _trainable_tensors(model) -> Dict[str, torch.Tensor]:
    return {
        name: param.detach().clone()
        for name, param in model.named_parameters()
        if param.requires_grad
    }


def weight_regularizer(model, base_params: Dict[str, torch.Tensor]) -> torch.Tensor:
    reg = None
    for name, param in model.named_parameters():
        if name not in base_params:
            continue
        term = (param - base_params[name]).pow(2).sum()
        reg = term if reg is None else reg + term
    if reg is None:
        return torch.zeros((), device=next(model.parameters()).device)
    return reg


def max_state_delta(model, state: Dict[str, torch.Tensor], names: Sequence[str]) -> float:
    device = next(model.parameters()).device
    current = model.state_dict()
    delta = 0.0
    for name in names:
        if name not in current or name not in state:
            continue
        diff = (current[name] - state[name].to(device)).detach()
        if diff.numel() == 0:
            continue
        delta = max(delta, float(diff.abs().max().item()))
    return delta


def _strip_mask_channel(one_hot: torch.Tensor, n_classes: int) -> torch.Tensor:
    width = int(one_hot.shape[-1])
    if width == n_classes:
        return one_hot
    if width == n_classes + 1:
        return one_hot[..., :n_classes]
    raise ValueError(
        f"Categorical width {width} does not match {n_classes} or {n_classes + 1}."
    )


def _install_generated_bonds(model, g: dgl.DGLGraph) -> None:
    """Loss-net reads ``e_1_true``. Generated graphs store bonds in ``e_1``."""
    if "e_1" not in g.edata:
        return
    bonds = _strip_mask_channel(g.edata["e_1"], model.n_bond_types).detach()
    g.edata["e_1_true"] = bonds


def molecule_energy(model, g: dgl.DGLGraph, positions: torch.Tensor) -> torch.Tensor:
    """Per-molecule energy of ``positions``. Discrete features are detached.

    Returns ``(B,)``. Multihead energies are reduced with the pose-head weights
    used by the task update.
    """
    _install_generated_bonds(model, g)
    node_batch_idx, _ = get_batch_idxs(g)
    kwargs = dict(
        positions=positions,
        node_batch_idx=node_batch_idx,
        batch_num_nodes=g.batch_num_nodes(),
        g=g,
        topology=getattr(model, "seal_topology", "complete"),
    )
    if getattr(model, "seal_input_mode", "coords_only") == "coords_plus_gt_ace":
        atom_key = "a_1" if "a_1" in g.ndata else "a_1_true"
        charge_key = "c_1" if "c_1" in g.ndata else "c_1_true"
        kwargs["atom_types"] = _strip_mask_channel(
            g.ndata[atom_key], model.n_atom_types
        ).detach()
        kwargs["charges"] = _strip_mask_channel(
            g.ndata[charge_key], model.n_atom_charges
        ).detach()

    energy = model.loss_net(**kwargs)
    if energy.dim() == 2:
        weights = getattr(model, "_pose_head_weights", [1.0] * energy.shape[-1])
        energy = multihead_pose_energy(energy, weights)
    if energy.dim() != 1 or energy.shape[0] != g.batch_size:
        raise RuntimeError(
            f"Expected per-molecule energy {(g.batch_size,)}, got {tuple(energy.shape)}"
        )
    return energy


def _fake_mask(model, g: dgl.DGLGraph) -> Optional[torch.Tensor]:
    if not getattr(model, "fake_atoms", False):
        return None
    atom_key = "a_1" if "a_1" in g.ndata else "a_1_true"
    atoms = _strip_mask_channel(g.ndata[atom_key], model.n_atom_types)
    return fake_atom_mask(atoms, True)


def remove_com(
    positions: torch.Tensor,
    node_batch_idx: torch.Tensor,
    batch_size: int,
) -> torch.Tensor:
    """Subtract each molecule's center of mass. Matches vector-field ``remove_com``."""
    summed = torch.zeros(batch_size, 3, device=positions.device, dtype=positions.dtype)
    summed = summed.scatter_add(
        0, node_batch_idx.unsqueeze(-1).expand_as(positions), positions
    )
    counts = torch.zeros(batch_size, device=positions.device, dtype=positions.dtype)
    counts = counts.scatter_add(
        0, node_batch_idx, torch.ones(positions.shape[0], device=positions.device, dtype=positions.dtype)
    )
    mean = summed / counts.clamp(min=1).unsqueeze(-1)
    return positions - mean[node_batch_idx]


def empty_batch_graph(
    n_atoms: torch.Tensor, device: torch.device
) -> Tuple[dgl.DGLGraph, torch.Tensor, torch.Tensor]:
    edge_idxs = {}
    graphs = []
    for n_atoms_i in n_atoms.tolist():
        n_atoms_i = int(n_atoms_i)
        if n_atoms_i not in edge_idxs:
            edge_idxs[n_atoms_i] = build_edge_idxs(n_atoms_i)
        src, dst = edge_idxs[n_atoms_i]
        graphs.append(
            dgl.graph((src.to(device), dst.to(device)), num_nodes=n_atoms_i, device=device)
        )
    g = dgl.batch(graphs)
    node_batch_idx, _ = get_batch_idxs(g)
    return g, node_batch_idx, get_upper_edge_mask(g)


def sample_prior_graph(model, n_atoms: torch.Tensor, device: torch.device):
    """Build a batched prior graph. Features are detached from any later update."""
    g, node_batch_idx, upper_edge_mask = empty_batch_graph(n_atoms, device)
    g = model.sample_prior(g, node_batch_idx, upper_edge_mask)
    for feat in ("x_0", "a_0", "c_0"):
        g.ndata[feat] = g.ndata[feat].detach()
    g.edata["e_0"] = g.edata["e_0"].detach()
    prior = {
        "x_0": g.ndata["x_0"].detach().clone(),
        "a_0": g.ndata["a_0"].detach().clone(),
        "c_0": g.ndata["c_0"].detach().clone(),
        "e_0": g.edata["e_0"].detach().clone(),
        "n_atoms": n_atoms.detach().cpu().clone(),
    }
    return prior


def graph_from_prior(prior: dict, device: torch.device):
    g, node_batch_idx, upper_edge_mask = empty_batch_graph(prior["n_atoms"], device)
    g.ndata["x_0"] = prior["x_0"].to(device).clone()
    g.ndata["a_0"] = prior["a_0"].to(device).clone()
    g.ndata["c_0"] = prior["c_0"].to(device).clone()
    g.edata["e_0"] = prior["e_0"].to(device).clone()
    return g, node_batch_idx, upper_edge_mask


def _call_with_seed(seed: int, fn):
    """Run ``fn`` against a fixed RNG stream, then restore the previous stream.

    CTMC sampling draws bond and atom types inside the integrator. Reusing one
    seed makes a batch's re-forward a function of the weights rather than a
    new random molecule.
    """
    cpu_state = torch.get_rng_state()
    cuda_state = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    torch.manual_seed(int(seed))
    if cuda_state is not None:
        torch.cuda.manual_seed_all(int(seed))
    try:
        return fn()
    finally:
        torch.set_rng_state(cpu_state)
        if cuda_state is not None:
            torch.cuda.set_rng_state_all(cuda_state)


def integrate_graph(
    model,
    g: dgl.DGLGraph,
    node_batch_idx: torch.Tensor,
    upper_edge_mask: torch.Tensor,
    n_timesteps: int,
    stochasticity: Optional[float] = 0.0,
    high_confidence_threshold: Optional[float] = 0.0,
) -> dgl.DGLGraph:
    kwargs = dict(
        upper_edge_mask=upper_edge_mask,
        n_timesteps=int(n_timesteps),
        visualize=False,
    )
    if model.parameterization == "ctmc":
        kwargs["stochasticity"] = stochasticity
        kwargs["high_confidence_threshold"] = high_confidence_threshold
    return model.vector_field.integrate(g, node_batch_idx, **kwargs)


def gbi_step_positions(
    model,
    g: dgl.DGLGraph,
    positions: torch.Tensor,
    *,
    eps: float,
    line_search: bool = True,
    line_search_max_tries: int = 8,
    line_search_shrink: float = 0.5,
) -> Tuple[torch.Tensor, dict]:
    """One gradient step on coordinates. Discrete graph features stay fixed."""
    if eps <= 0:
        raise ValueError("eps must be > 0")
    if line_search and not (0.0 < line_search_shrink < 1.0):
        raise ValueError("line_search_shrink must be in (0, 1)")

    node_batch_idx, _ = get_batch_idxs(g)
    batch_size = int(g.batch_size)
    fake = _fake_mask(model, g)

    y_leaf = positions.detach().requires_grad_(True)
    with torch.enable_grad():
        energy = molecule_energy(model, g, y_leaf)
        grad = torch.autograd.grad(energy.mean(), y_leaf)[0]
    grad = grad.detach()
    if fake is not None:
        grad = grad.clone()
        grad[fake] = 0

    y_base = y_leaf.detach()
    with torch.no_grad():
        energy_before = molecule_energy(model, g, y_base)
        accepted = torch.zeros(batch_size, dtype=torch.bool, device=y_base.device)
        y_out = y_base.clone()
        step = y_base.new_full((batch_size,), float(eps))
        tries = 0

        def _candidate(step_vec: torch.Tensor) -> torch.Tensor:
            step_n = step_vec[node_batch_idx].unsqueeze(-1)
            return remove_com(y_base - step_n * grad, node_batch_idx, batch_size)

        if line_search:
            for tries in range(1, max(1, int(line_search_max_tries)) + 1):
                y_try = _candidate(step)
                energy_try = molecule_energy(model, g, y_try)
                newly = (energy_try < energy_before) & ~accepted
                if bool(newly.any().item()):
                    node_new = newly[node_batch_idx]
                    y_out = y_out.clone()
                    y_out[node_new] = y_try[node_new]
                    accepted = accepted | newly
                if bool(accepted.all().item()):
                    break
                step = torch.where(accepted, step, step * float(line_search_shrink))
        else:
            y_out = _candidate(step)
            energy_try = molecule_energy(model, g, y_out)
            accepted = energy_try < energy_before
            tries = 1

        energy_after = molecule_energy(model, g, y_out)

    info = {
        "n_accept": int(accepted.sum().item()) if line_search else batch_size,
        "n_molecules": batch_size,
        "tries": int(tries),
        "energy_before": energy_before.detach(),
        "energy_after": energy_after.detach(),
        "grad_norm": float(grad.norm().item()),
        "coord_delta": float((y_out - y_base).norm().item()),
    }
    return y_out.detach(), info


def run_position_gbi(
    model,
    n_atoms: torch.Tensor,
    *,
    n_timesteps: int,
    num_iters: int,
    eps: float,
    line_search: bool = True,
    line_search_max_tries: int = 8,
    line_search_shrink: float = 0.5,
    stochasticity: float = 0.0,
    high_confidence_threshold: float = 0.0,
    device: torch.device,
) -> dict:
    """Sample one batch, then refine coordinates for ``num_iters`` steps."""
    model.eval()
    freeze_loss_net(model)
    with torch.no_grad():
        prior = sample_prior_graph(model, n_atoms, device)
        g, node_batch_idx, upper_edge_mask = graph_from_prior(prior, device)
        g = integrate_graph(
            model,
            g,
            node_batch_idx,
            upper_edge_mask,
            n_timesteps,
            stochasticity=stochasticity,
            high_confidence_threshold=high_confidence_threshold,
        )
        positions = g.ndata["x_1"].detach().clone()

    initial_positions = positions.clone()
    energies = [molecule_energy(model, g, positions).detach()]
    n_accept = []
    coord_deltas = []
    for _ in range(int(num_iters)):
        positions, info = gbi_step_positions(
            model,
            g,
            positions,
            eps=eps,
            line_search=line_search,
            line_search_max_tries=line_search_max_tries,
            line_search_shrink=line_search_shrink,
        )
        energies.append(info["energy_after"].detach())
        n_accept.append(info["n_accept"])
        coord_deltas.append(info["coord_delta"])

    g.ndata["x_1"] = positions
    g.ndata["x_t"] = positions
    return {
        "energies": torch.stack(energies, dim=0),  # (T+1, B)
        "n_accept": n_accept,
        "coord_deltas": coord_deltas,
        "coord_rms": float((positions - initial_positions).pow(2).mean().sqrt().item()),
        "positions": positions,
        "graph": g,
    }


def _select_best(
    energies: List[torch.Tensor],
    positions: List[torch.Tensor],
    node_batch_idx: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    best_energy = energies[0].detach().clone()
    best_positions = positions[0].detach().clone()
    for energy, pose in zip(energies[1:], positions[1:]):
        better = energy < best_energy
        best_energy = torch.where(better, energy, best_energy)
        node_better = better[node_batch_idx].unsqueeze(-1)
        best_positions = torch.where(node_better, pose, best_positions)
    return best_energy, best_positions


def optimize_batch_weights(
    model,
    n_atoms: torch.Tensor,
    *,
    base_state: Dict[str, torch.Tensor],
    scope: str,
    num_iters: int,
    eta: float,
    alpha: float,
    n_timesteps: int,
    device: torch.device,
    stochasticity: float = 0.0,
    high_confidence_threshold: float = 0.0,
) -> dict:
    """SGD on one batch. Weights are restored to ``W0`` before the first step.

    The prior is drawn once and reused, matching a fixed input that is
    re-forwarded after every parameter update.
    """
    restore_state(model, base_state)
    model.eval()
    params = set_trainable_scope(model, scope)
    trainable_names = [name for name, param in model.named_parameters() if param.requires_grad]
    entry_delta = max_state_delta(model, base_state, trainable_names)
    base_params = _trainable_tensors(model)
    optimizer = torch.optim.SGD(params, lr=float(eta))

    with torch.no_grad():
        prior = sample_prior_graph(model, n_atoms, device)
    prior_seed = int(torch.randint(0, 2**31 - 1, ()).item())

    def _forward():
        def _integrate():
            g, node_batch_idx, upper_edge_mask = graph_from_prior(prior, device)
            g = integrate_graph(
                model,
                g,
                node_batch_idx,
                upper_edge_mask,
                n_timesteps,
                stochasticity=stochasticity,
                high_confidence_threshold=high_confidence_threshold,
            )
            positions = g.ndata["x_1"]
            energy = molecule_energy(model, g, positions)
            return energy, positions, node_batch_idx

        return _call_with_seed(prior_seed, _integrate)

    energies: List[torch.Tensor] = []
    poses: List[torch.Tensor] = []
    with torch.no_grad():
        energy0, pose0, node_batch_idx0 = _forward()
    energies.append(energy0.detach())
    poses.append(pose0.detach())

    grad_norm = 0.0
    for _ in range(int(num_iters)):
        optimizer.zero_grad(set_to_none=True)
        energy, _pose, _idx = _forward()
        loss = energy.mean() + float(alpha) * weight_regularizer(model, base_params)
        loss.backward()
        total_sq = 0.0
        for param in params:
            if param.grad is not None:
                total_sq += float(param.grad.detach().pow(2).sum().item())
        grad_norm = total_sq ** 0.5
        optimizer.step()
        with torch.no_grad():
            energy_new, pose_new, node_batch_idx0 = _forward()
        energies.append(energy_new.detach())
        poses.append(pose_new.detach())

    best_energy, best_positions = _select_best(energies, poses, node_batch_idx0)
    return {
        "energies": torch.stack(energies, dim=0),  # (T+1, B)
        "best_energy": best_energy,
        "best_positions": best_positions,
        "grad_norm": grad_norm,
        "entry_delta": entry_delta,
        "exit_delta": max_state_delta(model, base_state, trainable_names),
        "n_trainable": len(params),
    }


def load_model(checkpoint: Optional[str], model_dir: Optional[str], device: torch.device):
    from flowmol.models.flowmol import FlowMol

    if model_dir:
        ckpt = Path(model_dir) / "checkpoints" / "last.ckpt"
    elif checkpoint:
        ckpt = Path(checkpoint)
    else:
        raise ValueError("Pass --checkpoint or --model_dir.")
    if not ckpt.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt}")
    model = FlowMol.load_from_checkpoint(ckpt, map_location=device)
    model = model.to(device).eval()
    if model.loss_net is None:
        raise RuntimeError(
            f"{ckpt} has no loss_net. GBI needs a SEAL checkpoint (seal.type dynamic or static)."
        )
    freeze_loss_net(model)
    return model


def write_iteration_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)


def stack_batch_energies(chunks: List[torch.Tensor]) -> torch.Tensor:
    """Concatenate batch energies recorded as (T+1, B) tensors."""
    width = chunks[0].shape[0]
    if any(chunk.shape[0] != width for chunk in chunks):
        raise ValueError("Every batch must record the same number of iterations.")
    return torch.cat(chunks, dim=1)


def build_debug_model(device: torch.device):
    """Tiny random FlowMol with a loss-net, for checking the update loops."""
    import tempfile

    from flowmol.models.flowmol import FlowMol

    tmp = tempfile.mkdtemp(prefix="flowmol_gbi_debug_")
    root = Path(tmp)
    hist = root / "train_data_n_atoms_histogram.pt"
    torch.save((torch.tensor([5, 6]), torch.tensor([1.0, 1.0])), hist)
    (root / "train_data_marginal_dists.pt").touch()
    (root / "train_data_valencies_dummy.json").write_text('{"C": {"0": [4]}}\n', encoding="utf-8")

    model = FlowMol(
        atom_type_map=["C", "N", "O", "F", "H"],
        n_atoms_hist_file=str(hist),
        marginal_dists_file=str(root / "train_data_marginal_dists.pt"),
        n_atom_charges=3,
        parameterization="ctmc",
        total_loss_weights={"x": 1.0, "a": 1.0, "c": 1.0, "e": 1.0},
        lr_scheduler_config={
            "base_lr": 1e-4,
            "weight_decay": 0.0,
            "warmup_length": 0,
            "restart_interval": 0,
            "restart_type": "cosine",
        },
        interpolant_scheduler_config={"schedule_type": "linear"},
        vector_field_config={
            "n_vec_channels": 4,
            "n_hidden_scalars": 16,
            "n_hidden_edge_feats": 16,
            "n_recycles": 1,
            "n_molecule_updates": 1,
            "convs_per_update": 2,
            "n_message_gvps": 1,
            "n_update_gvps": 1,
            "n_expansion_gvps": 1,
            "separate_mol_updaters": False,
            "message_norm": "sum",
            "rbf_dim": 4,
            "rbf_dmax": 10,
        },
        prior_config={
            "x": {"type": "centered-normal", "kwargs": {"std": 1.0}},
            "a": {"type": "ctmc", "kwargs": {}},
            "c": {"type": "ctmc", "kwargs": {}},
            "e": {"type": "ctmc", "kwargs": {}},
        },
        default_n_timesteps=4,
        seal_config={
            "type": "static",
            "architecture": "linear",
            "input_mode": "coords_plus_gt_ace",
            "topology": "complete",
            "d_model": 32,
            "n_layers": 2,
        },
    )
    model = model.to(device).eval()
    freeze_loss_net(model)
    return model
