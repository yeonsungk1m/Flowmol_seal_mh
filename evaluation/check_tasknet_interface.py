"""Check that a task-net honours the SEAL host interface (CPU, a few molecules).

  python evaluation/check_tasknet_interface.py configs/experiments/qm9/mega_quick/mh_const.yaml
  python evaluation/check_tasknet_interface.py configs/experiments/qm9/flowmol/mh_const.yaml

Asserts, for one val batch:
  - training forward returns losses {x, a, c, e} and x_hat with the batch's node count and order
  - the SEAL training step runs (loss-net + task-net update) when the config enables SEAL
  - eval-mode prediction (confidence probe path) returns the same shape
  - sampling returns SampledMolecule objects that build RDKit molecules
"""
import argparse
import sys
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO), str(REPO / 'tasknet')]

from flowmol.model_utils.load import (apply_overrides, data_module_from_config,  # noqa: E402
                                      model_from_config, read_config_file, tasknet_name)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('config', type=Path)
    p.add_argument('--batch_size', type=int, default=4)
    p.add_argument('--n_sample', type=int, default=2)
    p.add_argument('--timesteps', type=int, default=5)
    args = p.parse_args()

    config = read_config_file(args.config)
    config = apply_overrides(config, [f'training.batch_size={args.batch_size}', 'training.num_workers=0'])
    if tasknet_name(config) != 'flowmol':
        config['mol_fm']['fake_atom_p'] = 0.0
        config['mol_fm']['distort_p'] = 0.0

    dm = data_module_from_config(config)
    dm.setup('fit')
    g = next(iter(dm.val_dataloader()))
    model = model_from_config(config)
    model.train()
    print(f'tasknet={model.tasknet}  batch: {g.batch_size} molecules, {g.num_nodes()} atoms, {g.num_edges()} edges')

    losses, out, node_batch_idx = model._forward_pass(g.clone())
    assert set(losses) == {'x', 'a', 'c', 'e'}, losses.keys()
    assert all(torch.isfinite(v) for v in losses.values()), losses
    assert out['x'].shape == g.ndata['x_1_true'].shape, (out['x'].shape, g.ndata['x_1_true'].shape)
    assert out['x'].requires_grad
    assert torch.equal(node_batch_idx.cpu(), torch.repeat_interleave(
        torch.arange(g.batch_size), g.batch_num_nodes()).cpu())
    print('forward ok:', {k: round(float(v), 4) for k, v in losses.items()})

    x_eval, _ = model._vf_predict_x(g.clone(), eval_mode=True)
    assert x_eval.shape == g.ndata['x_1_true'].shape and not x_eval.requires_grad
    print('eval-mode predict ok')

    if model.seal_enabled:
        e = model.loss_net(**model._loss_net_kwargs(g, out['x'], node_batch_idx)) \
            if not model.seal_multihead else model._loss_net_on_poses(g, out['x'].unsqueeze(0), node_batch_idx)
        assert torch.isfinite(e).all()
        (sum(losses.values()) + e.mean()).backward()
        assert any(p.grad is not None for p in model.vector_field.parameters()), 'no task-net gradient'
        print('loss-net on x_hat ok, energy shape', tuple(e.shape), '-> gradient reaches the task-net')

    if model.tasknet == 'megalodon':
        # Gold molecules through the same conversion sampling uses: Megalodon format -> host graph
        # -> SampledMolecule. Every one should come back valid; otherwise the conversion is wrong.
        import dgl
        from flowmol.analysis.molecule_builder import SampledMolecule
        from flowmol.data_processing.utils import get_upper_edge_mask
        vf = model.vector_field
        b = vf._batch_from_graph(g)
        gold = vf._graph_from_samples({k: b[k] for k in ('x', 'h', 'charges', 'edge_attr')},
                                      b['batch'], b['edge_index'], g.batch_num_nodes())
        gold.edata['ue_mask'] = get_upper_edge_mask(gold)
        gold_mols = [SampledMolecule(g_i, model.atom_type_map, ctmc_mol=False, fake_atoms=False)
                     for g_i in dgl.unbatch(gold.cpu())]
        frac = model.sample_analyzer.compute_validity(gold_mols)['frac_valid_mols']
        assert frac == 1.0, f'gold round-trip valid fraction {frac}'
        print('gold round-trip through the sampling conversion ok: all', len(gold_mols), 'molecules valid')

    model.eval()
    n_atoms = model.sample_n_atoms(args.n_sample)
    mols = model.sample(n_atoms, n_timesteps=args.timesteps, device='cpu')
    assert len(mols) == args.n_sample
    for m, n in zip(mols, n_atoms.tolist()):
        assert m.num_atoms == n, (m.num_atoms, n)
    print('sampling ok:', [m.num_atoms for m in mols], 'atoms;',
          sum(m.rdkit_mol is not None for m in mols), 'built RDKit molecules')
    print('ALL CHECKS PASSED')


if __name__ == '__main__':
    main()
