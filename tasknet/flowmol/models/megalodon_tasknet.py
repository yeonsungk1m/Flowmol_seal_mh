"""Megalodon as a SEAL task-net, behind the same interface as FlowMol's vector field.

The SEAL host (FlowMol LightningModule) keeps its data, loss-net and evaluation. This module
takes the host's DGL batch and returns what the host expects from any task-net:

  forward_train(g, epoch) -> (losses {x, a, c, e}, {'x': x_hat}, node_batch_idx)
  predict_x(g)            -> (x_hat, node_batch_idx)            (eval mode, no grad)
  sample_graph(n_atoms)   -> DGL graph with x_1, a_1, c_1, e_1   (for SampledMolecule)

x_hat is in the host's node order, so the loss-net sees the same node / edge features as
with FlowMol. Inside, everything is Megalodon's own: interpolants (flow matching or
diffusion), time sampling, self-conditioning, dynamics, loss functions, loss clamps, EMA.
The glue below follows megalodon/models/module.py (Graph3DInterpolantModel), which is not
imported because it depends on the `lightning` package.
"""

from __future__ import annotations

import sys
from copy import deepcopy
from pathlib import Path
from typing import Dict, List, Optional

import dgl
import torch
import torch.nn as nn
import torch.nn.functional as F

_MEGALODON_SRC = Path(__file__).resolve().parents[2] / 'megalodon' / 'src'
if str(_MEGALODON_SRC) not in sys.path:
    sys.path.insert(0, str(_MEGALODON_SRC))

from omegaconf import OmegaConf  # noqa: E402
from torch_geometric.utils import dense_to_sparse, sort_edge_index  # noqa: E402

from megalodon.dynamics.utils import InterpolantLossFunction  # noqa: E402
from megalodon.interpolant.builder import build_interpolant  # noqa: E402
from megalodon.models.denoising_models import ModelBuilder  # noqa: E402
from megalodon.models.self_conditioning import SelfConditioningBuilder  # noqa: E402
from megalodon.models.utils_train import ModelWithEMA  # noqa: E402

from flowmol.data_processing.utils import build_edge_idxs, get_batch_idxs  # noqa: E402

# Megalodon variable name -> host loss key
_LOSS_KEYS = {'x': 'x', 'h': 'a', 'charges': 'c', 'edge_attr': 'e'}


class MegalodonTaskNet(nn.Module):

    def __init__(self, megalodon_config: dict, n_atom_types: int, n_charges: int,
                 n_bond_types: int, marginal_dists_file: Path):
        super().__init__()
        cfg = deepcopy(megalodon_config)
        self.objective = cfg['objective']
        objective = cfg['objectives'][self.objective]
        self.optimizer_params = cfg['optimizer']
        self.lr_scheduler_params = cfg.get('lr_scheduler')
        self.gradient_clip_value = cfg.get('gradient_clip_value')

        # Class counts come from the host's data, not Megalodon's 17-atom / aromatic vocabulary.
        num_classes = {'x': 3, 'h': n_atom_types, 'edge_attr': n_bond_types, 'charges': n_charges}
        p_a, p_c, p_e, _ = torch.load(marginal_dists_file, weights_only=False)
        marginals = {'h': p_a, 'charges': p_c, 'edge_attr': p_e}

        interp_cfg = objective['interpolant']
        for var in interp_cfg['variables']:
            var['num_classes'] = num_classes[var['variable_name']]
        self.interpolant_params = OmegaConf.create(interp_cfg)
        self.global_variable = self.interpolant_params.global_variable_name
        self.interpolants = self._build_interpolants(marginals)

        self.loss_params = OmegaConf.create(objective['loss'])
        self.loss_functions = self._build_loss_functions()

        dyn = cfg['dynamics']
        model_args = dict(dyn['model_args'])
        # h carries atom types and the charges concatenated onto them.
        model_args['atom_classes'] = n_atom_types + n_charges
        model_args['edge_classes'] = n_bond_types
        wrapper_args = {'timesteps': self.interpolant_params.timesteps,
                        'time_type': self.interpolant_params.time_type}
        ema = bool(cfg.get('ema', True))
        self.dynamics = ModelWithEMA(
            ModelBuilder().create_model(dyn['model_name'], model_args, wrapper_args), ema)

        # Self-conditioning: x_t -> x'_1 (no grad) -> x_1 conditioned on x'_1; x_1 is what the
        # loss-net scores. During training a step takes this path with probability self_conditioning_prob.
        self.self_conditioning_prob = float(cfg.get('self_conditioning_prob', 0.5))
        self.self_conditioning_module = None
        if cfg.get('use_self_conditioning', True) and cfg.get('self_conditioning') is not None:
            sc = deepcopy(cfg['self_conditioning'])
            for var in sc['variables']:
                var['inp_dim'] = self.interpolants[var['variable_name']].num_classes
            self.self_conditioning_module = ModelWithEMA(
                SelfConditioningBuilder().create_self_cond(sc), ema)

    # ------------------------------------------------------------------ setup
    def _build_interpolants(self, marginals):
        interpolants = nn.ModuleDict()
        for interp_param in self.interpolant_params.variables:
            name = interp_param.variable_name
            if not interp_param.interpolant_type:
                interpolants[name] = None
                continue
            params = OmegaConf.to_container(interp_param, resolve=True)
            if params.get('prior_type') in ('mask', 'absorb'):
                params['num_classes'] += 1
                interp_param.num_classes = params['num_classes']
            elif params.get('prior_type') in ('custom', 'data'):
                # Megalodon reads a .npy marginal; here it is the host's training-set marginal.
                params['custom_prior'] = marginals[name].float()[:params['num_classes']]
            interpolants[name] = build_interpolant(**params)
        self.interpolant_param_variables = {
            p.variable_name: p for p in self.interpolant_params.variables
        }
        return interpolants

    def _build_loss_functions(self):
        self.use_loss_clamps = bool(self.loss_params.get('use_loss_clamps', False))
        self.loss_clamp_epoch_threshold = self.loss_params.get('loss_clamp_epoch_threshold', 10)
        self.loss_clamps = dict(self.loss_params['loss_clamps']) if self.use_loss_clamps else {}
        loss_functions = {}
        for lp in self.loss_params.variables:
            kwargs = dict(loss_scale=lp.loss_scale, aggregation=lp.aggregate, continuous=lp.continuous)
            if 'use_distance' in lp:
                kwargs.update(use_distance=lp.use_distance, distance_scale=lp.distance_scale)
            loss_functions[lp.variable_name] = InterpolantLossFunction(**kwargs)
        return loss_functions

    @property
    def device(self):
        return next(self.dynamics.model.parameters()).device

    def trainable_parameters(self):
        return [p for p in self.parameters() if p.requires_grad]

    def make_optimizer(self):
        op = self.optimizer_params
        if op['type'] != 'adamw':
            raise NotImplementedError(f"megalodon optimizer {op['type']!r}")
        return torch.optim.AdamW(self.trainable_parameters(), lr=op['lr'],
                                 amsgrad=op.get('amsgrad', False),
                                 weight_decay=op.get('weight_decay', 0.0))

    def update_ema(self):
        self.dynamics.update_ema_parameters()
        if self.self_conditioning_module is not None:
            self.self_conditioning_module.update_ema_parameters()

    # ------------------------------------------------------- host DGL -> Megalodon
    def _batch_from_graph(self, g: dgl.DGLGraph) -> dict:
        node_batch_idx, _ = get_batch_idxs(g)
        src, dst = g.edges()
        edge_index, edge_attr = sort_edge_index(
            torch.stack([src, dst]), g.edata['e_1_true'].argmax(-1), sort_by_row=False)
        return {
            'batch': node_batch_idx,
            'x': g.ndata['x_1_true'],
            'h': g.ndata['a_1_true'].argmax(-1),
            'charges': g.ndata['c_1_true'].argmax(-1) - 2,  # raw charge; offset added in pre_format
            'edge_index': edge_index,
            'edge_attr': edge_attr,
        }

    # ------------------------------------------------- module.py glue (training)
    def _sample_time(self, batch):
        batch_size = int(batch['batch'].max()) + 1
        ip = self.interpolant_params
        return self.interpolants[self.global_variable].sample_time(
            num_samples=batch_size, device=batch['batch'].device,
            method=ip.sample_time_method, mean=ip.sample_time_mean,
            scale=ip.sample_time_scale, min_t=ip.min_t)

    def _pre_format(self, batch):
        for name, ip in self.interpolant_param_variables.items():
            if 'discrete' in str(ip.interpolant_type) and ip.prior_type in ('mask', 'absorb'):
                batch[name] = torch.cat([batch[name], torch.zeros(batch[name].shape[0], 1,
                                                                  device=batch[name].device)], dim=1)
            if name == 'charges':
                batch['charges'] = batch['charges'] + ip.offset
        return batch

    def _interpolate(self, batch, time):
        for name, ip in self.interpolant_param_variables.items():
            interpolant = self.interpolants[name]
            if interpolant is None:
                batch[f'{name}_t'] = batch[name]
            elif name == 'edge_attr':
                _, batch[f'{name}_t'], _ = interpolant.interpolate_edges(
                    batch['batch'], batch[name], batch['edge_index'], time)
            else:
                _, batch[f'{name}_t'], _ = interpolant.interpolate(batch['batch'], batch[name], time)
            if 'concat' in ip or 'discrete' in str(ip.interpolant_type):
                batch[f'{name}_t'] = F.one_hot(batch[f'{name}_t'], ip.num_classes).float()
        return batch

    def _one_hot(self, batch):
        for ip in self.interpolant_params.variables:
            if ip.interpolant_type is not None and 'discrete' in ip.interpolant_type:
                batch[f'{ip.variable_name}_t'] = F.one_hot(
                    batch[f'{ip.variable_name}_t'], ip.num_classes).float()
        return batch

    def _aggregate(self, batch):
        for ip in self.interpolant_params.variables:
            if 'concat' in ip and ip['concat'] is not None:
                batch[f'{ip.concat}_og'] = batch[f'{ip.concat}_t']
                batch[f'{ip.concat}_t'] = torch.cat(
                    [batch[f'{ip.concat}_t'], batch[f'{ip.variable_name}_t']], dim=-1)
        return batch

    def _separate(self, out, batch):
        for ip in self.interpolant_params.variables:
            if 'concat' in ip or 'discrete' in str(ip.interpolant_type):
                key = ip.variable_name
                keys = [key]
                interpolant_type = ip.interpolant_type
                if 'concat' in ip:
                    target = ip.concat
                    keys.append(target)
                    k = ip.num_classes
                    n = out[f'{target}_logits'].shape[-1]
                    out[f'{target}_logits'], out[f'{key}_logits'] = torch.split(
                        out[f'{target}_logits'], [n - k, k], dim=-1)
                    interpolant_type = self.interpolant_param_variables[target].interpolant_type
                for _key in keys:
                    if f'{_key}_og' in batch:
                        batch[f'{_key}_t'] = batch[f'{_key}_og']
                    if self.interpolants[_key] and self.interpolants[_key].prior_type in ('absorb', 'mask'):
                        logits = out[f'{_key}_logits'].clone()
                        logits[:, -1] = -1e9
                    else:
                        logits = out[f'{_key}_logits']
                    if 'diffusion' in interpolant_type:  # diffusion steps on probabilities
                        out[f'{_key}_hat'] = logits.softmax(dim=-1)
                    else:  # discrete flow matching steps on logits
                        out[f'{_key}_hat'] = out[f'{_key}_logits']
        return out, batch

    def _self_conditioning(self, batch, time, conditional_batch=None):
        pre = {}
        if self.training:
            with torch.no_grad():
                batch = self._aggregate(batch)
                out = self.dynamics(batch, time)
                conditional_batch, batch = self._separate(out, batch)
            batch, pre = self.self_conditioning_module(batch, conditional_batch)
            if torch.rand(1).item() >= self.self_conditioning_prob:
                for key in pre:
                    batch[key] = pre[key] + 0 * batch[key]  # plain x_t step; keeps self-cond params in the graph
        elif conditional_batch is not None and len(conditional_batch) > 0:
            batch, pre = self.self_conditioning_module(batch, conditional_batch)
        return batch, pre

    def _forward(self, batch, time):
        batch = self._pre_format(batch)
        batch = self._interpolate(batch, time)
        if self.self_conditioning_module is not None:
            batch, _ = self._self_conditioning(batch, time)
        batch = self._aggregate(batch)
        out = self.dynamics(batch, time)
        return self._separate(out, batch)

    def _losses(self, batch, out, time, epoch):
        batch_geo = batch['batch']
        ws_t = self.interpolants[self.global_variable].loss_weight_t(time)
        losses = {}
        for key, loss_fn in self.loss_functions.items():
            level = None
            if self.use_loss_clamps and epoch >= self.loss_clamp_epoch_threshold:
                level = self.loss_clamps.get(key)
            elif not self.use_loss_clamps and key == 'x':
                level = 10.0
            if 'edge' in key:
                sub_loss, _ = loss_fn.edge_loss(
                    batch_geo, out['edge_attr_logits'], batch['edge_attr'],
                    index=batch['edge_index'][1], num_atoms=batch_geo.size(0),
                    batch_weight=ws_t, level=level)
            elif loss_fn.continuous:
                sub_loss, _ = loss_fn(batch_geo, out[f'{key}_hat'], batch[key],
                                      batch_weight=ws_t, level=level)
            else:
                true_data = batch[key]
                if true_data.dim() > 1:
                    true_data = true_data.argmax(dim=-1)
                sub_loss, _ = loss_fn(batch_geo, out[f'{key}_logits'], true_data,
                                      batch_weight=ws_t, level=level)
            losses[_LOSS_KEYS[key]] = sub_loss
        return losses

    # ------------------------------------------------------------ host interface
    def forward_train(self, g: dgl.DGLGraph, epoch: int = 0):
        batch = self._batch_from_graph(g)
        time = self._sample_time(batch)
        out, batch = self._forward(batch, time)
        return self._losses(batch, out, time, epoch), {'x': out['x_hat']}, batch['batch']

    @torch.no_grad()
    def predict_x(self, g: dgl.DGLGraph):
        was_training = self.training
        self.eval()
        try:
            batch = self._batch_from_graph(g)
            out, batch = self._forward(batch, self._sample_time(batch))
        finally:
            self.train(was_training)
        return out['x_hat'], batch['batch']

    @torch.no_grad()
    def sample_graph(self, n_atoms: torch.Tensor, n_timesteps: Optional[int] = None) -> dgl.DGLGraph:
        """Megalodon sampling loop (module.py: sample) for the given atom counts."""
        device = self.device
        ip = self.interpolant_params
        time_type = self.interpolants[self.global_variable].time_type
        timesteps = int(n_timesteps or ip.timesteps)
        if time_type != 'continuous' and timesteps != ip.timesteps:
            # Discrete-time diffusion is defined on the training grid only.
            timesteps = int(ip.timesteps)
        if time_type == 'continuous':
            if ip.get('sample_time_discretization', 'linear') == 'log':
                timeline = (1 - torch.logspace(-2, 0, timesteps + 1)).flip(dims=[0]).tolist()
            else:
                timeline = torch.linspace(ip.min_t, 1, timesteps + 1).tolist()
            dts = [t1 - t0 for t0, t1 in zip(timeline[:-1], timeline[1:])]
        else:
            timeline = torch.arange(timesteps + 1)
            dts = [1 / timesteps] * timesteps

        n_atoms = n_atoms.to(device)
        num_samples = n_atoms.shape[0]
        batch_index = torch.repeat_interleave(torch.arange(num_samples, device=device), n_atoms)
        adj = torch.eq(batch_index.unsqueeze(0), batch_index.unsqueeze(-1)).int().fill_diagonal_(0)
        edge_index, _ = dense_to_sparse(adj)
        edge_index = sort_edge_index(edge_index, sort_by_row=False)
        total_num_atoms = int(n_atoms.sum())

        data, prior = {}, {}
        for key, interpolant in self.interpolants.items():
            if interpolant is None:
                data[f'{key}_t'] = torch.zeros(
                    (total_num_atoms, self.interpolant_param_variables[key].num_classes), device=device)
                continue
            if 'edge' in key:
                prior[key], edge_index = interpolant.prior_edges(
                    batch_index, (edge_index.size(1), interpolant.num_classes), edge_index, device)
                data[f'{key}_t'] = prior[key]
            else:
                data[f'{key}_t'] = prior[key] = interpolant.prior(
                    batch_index, (total_num_atoms, interpolant.num_classes), device)

        out = {}
        for idx, dt in enumerate(dts):
            time = torch.tensor([timeline[idx]] * num_samples, device=device)
            data = self._one_hot(data)
            pre = {}
            if self.self_conditioning_module is not None:
                data, pre = self._self_conditioning(data, time, conditional_batch=out)
            data = self._aggregate(data)
            data['batch'] = batch_index
            data['edge_index'] = edge_index
            out = self.dynamics(data, time, conditional_batch=out, timesteps=timesteps)
            out, data = self._separate(out, data)
            for key in pre:
                data[key] = pre[key]
            for key, interpolant in self.interpolants.items():
                if interpolant is None:
                    continue
                if 'edge' in key:
                    edge_index, data[f'{key}_t'] = interpolant.step_edges(
                        batch_index, edge_index=edge_index, edge_attr_t=data[f'{key}_t'],
                        edge_attr_hat=out[f'{key}_hat'], time=time, dt=dt)
                else:
                    data[f'{key}_t'] = interpolant.step(
                        xt=data[f'{key}_t'], x_hat=out[f'{key}_hat'], x0=prior[key],
                        batch=batch_index, time=time, dt=dt)

        samples = {}
        for v in ip.variables:
            key = v.variable_name
            if 'discrete' in v.interpolant_type:
                samples[key] = torch.argmax(out[f'{key}_hat'], dim=-1)
            else:
                samples[key] = out[f'{key}_hat']
            if 'offset' in v:
                samples[key] = samples[key] - v.offset
        return self._graph_from_samples(samples, batch_index, edge_index, n_atoms)

    def _graph_from_samples(self, samples, batch_index, edge_index, n_atoms) -> dgl.DGLGraph:
        """Back to the host format: one DGL graph per molecule, host edge order, one-hot features."""
        n_atom_types = self.interpolant_param_variables['h'].num_classes
        n_bond_types = self.interpolant_param_variables['edge_attr'].num_classes
        n_charges = self.interpolant_param_variables['charges'].num_classes
        n_total = int(n_atoms.sum())
        dense = torch.zeros(n_total, n_total, dtype=torch.long, device=edge_index.device)
        dense[edge_index[0], edge_index[1]] = samples['edge_attr'].long()
        offsets = torch.cumsum(n_atoms, 0) - n_atoms
        graphs = []
        for i in range(n_atoms.shape[0]):
            n, o = int(n_atoms[i]), int(offsets[i])
            src, dst = build_edge_idxs(n)
            src, dst = src.to(dense.device), dst.to(dense.device)
            g_i = dgl.graph((src, dst), num_nodes=n, device=dense.device)
            g_i.ndata['x_1'] = samples['x'][o:o + n]
            g_i.ndata['a_1'] = F.one_hot(samples['h'][o:o + n].long(), n_atom_types).float()
            g_i.ndata['c_1'] = F.one_hot(samples['charges'][o:o + n].long() + 2, n_charges).float()
            g_i.edata['e_1'] = F.one_hot(dense[o + src, o + dst], n_bond_types).float()
            graphs.append(g_i)
        return dgl.batch(graphs)


class MegalodonLR:
    """Megalodon's per-step LR schedule, driven by the host's step_lr(epoch_exact) calls.

    The host may call step_lr more than once per batch, so the LR is a function of the batch
    index rather than a call counter.
    """

    def __init__(self, optimizer, params: Optional[dict], batches_per_epoch_fn):
        self.optimizer = optimizer
        self.params = params
        self.batches_per_epoch_fn = batches_per_epoch_fn
        if params and params['type'] not in ('linear_warmup',):
            raise NotImplementedError(f"megalodon lr_scheduler {params['type']!r}")

    def step_lr(self, epoch_exact: float):
        if not self.params:
            return
        step = int(round(epoch_exact * self.batches_per_epoch_fn()))
        start = self.params['initial_lr'] / self.params['final_lr']
        frac = min(step, self.params['num_warmup_steps']) / max(self.params['num_warmup_steps'], 1)
        lr = self.params['final_lr'] * (start + (1.0 - start) * frac)
        for group in self.optimizer.param_groups:
            group['lr'] = lr
