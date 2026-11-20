"""Conditional sampling helpers: the 2D graph is given, only coordinates are generated.

Used by evaluation/test.py --cond_split. Works both for a model trained with mol_fm.cond_feats
and for an unconditional checkpoint loaded with cond_feats set (zero-shot), so the two can be
compared on the same molecules.
"""

from copy import deepcopy
from typing import Iterator, List, Tuple

import dgl
import torch

from flowmol.data_processing.dataset import MoleculeDataset
from evaluation.posthoc.lossnet_ranking import kabsch_align


def conditioning_dataset(config: dict, split: str) -> MoleculeDataset:
    """The split's molecules as the model sees them, minus fake atoms.

    Fake atoms are a training-time augmentation; a given molecule must be the real one, so they are
    off here even when the checkpoint was trained with them.
    """
    # Same keys data_module_from_config fills in, with fake atoms off.
    dataset_config = deepcopy(config['dataset'])
    dataset_config['fake_atom_p'] = 0.0
    dataset_config['fake_atom_std'] = config['mol_fm'].get('fake_atom_std', 1.0)
    dataset_config['explicit_aromaticity'] = config['mol_fm'].get('explicit_aromaticity', False)
    return MoleculeDataset(split, dataset_config, prior_config=config['mol_fm']['prior_config'])


def conditioning_batches(
    dataset: MoleculeDataset, n_mols: int, batch_size: int, device: str,
) -> Iterator[Tuple[dgl.DGLGraph, List[torch.Tensor]]]:
    """Batched graphs of the first n_mols molecules, with each one's reference conformer.

    The reference is x_1_true, which sample() does not use: it resamples the prior for the
    generated features, so the ground-truth coordinates never reach the model.
    """
    n_mols = min(int(n_mols), len(dataset))
    for start in range(0, n_mols, batch_size):
        mols = [dataset[i] for i in range(start, min(start + batch_size, n_mols))]
        refs = [g.ndata['x_1_true'].clone() for g in mols]
        yield dgl.batch(mols).to(device), refs


def conformer_rmsd(generated: torch.Tensor, reference: torch.Tensor) -> float:
    """Kabsch-aligned RMSD in Angstrom. Atom order is shared, so no graph matching is needed."""
    generated = generated.detach().cpu().double()
    reference = reference.detach().cpu().double()
    if generated.shape != reference.shape:
        raise ValueError(f'shape mismatch: generated {tuple(generated.shape)} vs reference {tuple(reference.shape)}')
    aligned = kabsch_align(generated, reference)
    return float((aligned - reference).pow(2).sum(-1).mean().sqrt())
