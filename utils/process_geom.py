import argparse
import atexit
import json
import pickle
import signal
import sys
from pathlib import Path
from typing import List
from collections import defaultdict

import numpy as np
import torch
import tqdm
import yaml
from rdkit import Chem
from multiprocessing import Pool

from flowmol.data_processing.geom import MoleculeFeaturizer, BatchMoleculeData
from flowmol.utils.dataset_stats import compute_p_c_given_a

class StreamingListUnpickler(pickle._Unpickler):
    """Unpickle a pickled top-level list without building it. Every batch the pickler appended to the
    top-level list (APPENDS, up to 1000 items; APPEND for a single item) goes to on_items and is then
    dropped, memo entries included. Classes (e.g. rdkit Mol) stay memoized because later items refer
    back to them; a reference to any other dropped object raises KeyError instead of loading wrong data."""

    def __init__(self, f, on_items):
        super().__init__(f)
        self.on_items = on_items
        self.n_memoized = 0

    def _is_top_list(self, obj):
        return obj is self.memo.get(0)

    def _flush(self, items):
        self.on_items(items)
        for key in [k for k, v in self.memo.items() if k != 0 and not isinstance(v, type)]:
            del self.memo[key]

    def load_memoize(self):
        # Keys count every MEMOIZE so far (not len(memo)) because flushed entries are deleted.
        self.memo[self.n_memoized] = self.stack[-1]
        self.n_memoized += 1

    def load_appends(self):
        if len(self.metastack) == 1 and len(self.metastack[0]) == 1 and self._is_top_list(self.metastack[0][0]):
            self._flush(self.pop_mark())
        else:
            super().load_appends()

    def load_append(self):
        if not self.metastack and len(self.stack) == 2 and self._is_top_list(self.stack[0]):
            self._flush([self.stack.pop()])
        else:
            super().load_append()

    dispatch = dict(pickle._Unpickler.dispatch)
    dispatch[pickle.MEMOIZE[0]] = load_memoize
    dispatch[pickle.APPENDS[0]] = load_appends
    dispatch[pickle.APPEND[0]] = load_append


class DatasetSizeReached(Exception):
    pass


def get_exit_handler(running_file: Path):
    def exit_handler(*args, **kwargs):
        running_file.unlink()
    return exit_handler

def setup_exit_handler(running_file: Path):

    if running_file.exists():
        print(f"Running file {running_file} already exists. Exiting.")
        sys.exit(0)

    # create running file
    running_file.touch()

    # remove running file when script exits
    atexit.register(get_exit_handler(running_file))

    # register exit handler on SIGTERM signal using signal module
    signal.signal(signal.SIGTERM, get_exit_handler(running_file))
    signal.signal(signal.SIGINT, get_exit_handler(running_file))

def parse_args():
    """Parse command line arguments using argparse."""
    p = argparse.ArgumentParser(description='Process geometry')

    p.add_argument('split_file', type=Path, help='path to split file')
    p.add_argument('--config', type=Path, help='config file path')

    p.add_argument('--start_idx', type=int, default=0, help='start index')
    p.add_argument('--end_idx', type=int, default=np.inf, help='end index')

    p.add_argument('--n_cpus', type=int, default=1, help='number of cpus to use when computing partial charges for confomers')
    p.add_argument('--chunk_size', type=int, default=100, help='number of molecules to process at a time')

    p.add_argument('--overwrite', action='store_true', help='overwrite existing files')
    p.add_argument('--save_interval', type=int, default=5, help='number of molecules after which to save processed data')

    # p.add_argument('--dataset_size', type=int, default=None, help='number of molecules in dataset, only used to truncate dataset for debugging')

    args = p.parse_args()

    # check that start_idx is before end_idx
    if args.start_idx >= args.end_idx:
        raise ValueError(f"start_idx must be less than end_idx")

    return args

def build_kekulized_valency_dict(unique_valencies):
    atom_type_idxs, atom_charges, valencies = unique_valencies.unbind(dim=1)
    
    unique_valencies_dict = {}
    for atom_type_idx, charge, valency in zip(atom_type_idxs, atom_charges, valencies):
        atom_type_idx = int(atom_type_idx)

        atom_type = config['dataset']['atom_map'][atom_type_idx]

        charge = int(charge)
        valency = int(valency)

        if atom_type not in unique_valencies_dict:
            unique_valencies_dict[atom_type] = {}
        if charge not in unique_valencies_dict[atom_type]:
            unique_valencies_dict[atom_type][charge] = []
        unique_valencies_dict[atom_type][charge].append(valency)
    return unique_valencies_dict

def build_explicit_arom_valency_dict(unique_valencies):
    atom_type_idxs, atom_charges, n_arom_bonds, non_arom_valencies = unique_valencies.unbind(dim=1)

    unique_valencies_dict = {}
    for atom_type_idx, charge, n_arom_bonds, non_arom_valency in zip(atom_type_idxs, atom_charges, n_arom_bonds, non_arom_valencies):
        atom_type_idx = int(atom_type_idx)

        atom_type = config['dataset']['atom_map'][atom_type_idx]

        charge = int(charge)
        n_arom_bonds = int(n_arom_bonds)
        non_arom_valency = int(non_arom_valency)

        if atom_type not in unique_valencies_dict:
            unique_valencies_dict[atom_type] = {}
        if charge not in unique_valencies_dict[atom_type]:
            unique_valencies_dict[atom_type][charge] = []
        unique_valencies_dict[atom_type][charge].append((n_arom_bonds, non_arom_valency))
    return unique_valencies_dict



if __name__ == "__main__":

    args = parse_args()

    # Avoid fork+torch mmap OOM when using multiprocessing.Pool workers.
    if args.n_cpus > 1:
        import multiprocessing as mp
        try:
            mp.set_start_method("spawn", force=True)
        except RuntimeError:
            pass

    # start_idx is not 0 or end_idx is not np.inf, then raise NotImplementedError
    if args.start_idx != 0 or args.end_idx != np.inf:
        raise NotImplementedError(f"dataset chunking not yet implemented")

    # if the overwrite or save_interval flags are set, then raise NotImplementedError
    if args.overwrite or args.save_interval != 5:
        raise NotImplementedError(f"overwrite and save_interval flags not yet implemented")

    # load config file
    with open(args.config, 'r') as f:
        config = yaml.load(f, Loader=yaml.FullLoader)

    # get number of conformers per molecule
    try:
        n_conformers = config['dataset']['confs_per_mol']
    except KeyError:
        n_conformers = None
    print(f'n_conformers set to {n_conformers}')


    # get processed data directory and create it if it doesn't exist
    processed_data_dir = Path(config['dataset']['processed_data_dir'])
    processed_data_dir.mkdir(exist_ok=True)

    output_dir = processed_data_dir 

    # determine output file name
    output_file = output_dir / f'{args.split_file.stem}_processed.pt'

    # get the raw data file
    raw_data_file = args.split_file

    # determine if we are processing the entire dataset or just a subset
    if args.start_idx == 0 and args.end_idx == np.inf:
        full_dataset = True
        args.save_interval = np.inf
    else:
        full_dataset = False

    if full_dataset:
        output_dir = processed_data_dir
    else:
        output_dir = processed_data_dir / 'chunks'
        output_dir.mkdir(exist_ok=True)

    if not full_dataset:
        raise NotImplementedError(f"dataset chunking is a stupid idea, make multiprocessing work instead")

    # determine output file name
    if full_dataset:
        output_file = output_dir / f'{args.split_file.stem}_processed.pt'
    else:
        output_file = output_dir / f'{args.split_file.stem}_{args.start_idx}_{args.end_idx}.pt'

    # get the directory where we write files for currently running jobs
    running_dir = processed_data_dir / 'running'
    running_dir.mkdir(exist_ok=True)

    # get the running file for this job
    running_file = running_dir / output_file.name

    # setup exit handler
    # setup_exit_handler(running_file)

    dataset_size = config['dataset']['dataset_size']
    explicit_aromaticity = config['mol_fm'].get('explicit_aromaticity', False)

    all_positions = []
    all_atom_types = []
    all_atom_charges = []
    all_bond_types = []
    all_bond_idxs = []
    n_bond_orders = 5 if explicit_aromaticity else 4
    all_bond_order_counts = torch.zeros(n_bond_orders, dtype=torch.int64)

    mol_featurizer = MoleculeFeaturizer(
        config['dataset']['atom_map'], 
        n_cpus=args.n_cpus,
        explicit_aromaticity=explicit_aromaticity,
        )

    # The raw pickle is one list of (smiles, [conformers]). Loading it whole needs more than 80 GB for
    # the train split, so it is unpickled one batch of molecules at a time; conformers are featurized
    # args.chunk_size at a time and dropped, and only the feature tensors are kept.
    failed_molecules = 0
    failure_counts = defaultdict(int)
    unique_valencies = None
    all_smiles = []
    pending = []  # conformers waiting for a full chunk

    progress = tqdm.tqdm(desc=f'{args.split_file.stem} conformers', unit='conf', file=sys.stdout,
                         mininterval=0.1 if sys.stdout.isatty() else 30)

    def featurize(molecule_chunk):
        global failed_molecules, unique_valencies
        batch_data: BatchMoleculeData = mol_featurizer.featurize_molecules(molecule_chunk)

        failed_molecules += len(batch_data.failed_idxs)
        for k, v in batch_data.failure_counts.items():
            failure_counts[k] += v

        all_positions.extend(batch_data.positions)
        all_atom_types.extend(batch_data.atom_types)
        all_atom_charges.extend(batch_data.atom_charges)
        all_bond_types.extend(batch_data.bond_types)
        all_bond_idxs.extend(batch_data.bond_idxs)
        all_bond_order_counts.add_(batch_data.bond_order_counts)

        if unique_valencies is None:
            unique_valencies = batch_data.unique_valencies
        else:
            unique_valencies = torch.unique(torch.cat((unique_valencies, batch_data.unique_valencies), dim=0), dim=0)

        progress.update(batch_data.n_mols)
        progress.set_postfix(mols=len(all_smiles), failed=failed_molecules)

        # early stopping - a feature only used for debugging / creating small datasets
        if dataset_size is not None and len(all_positions) > dataset_size:
            raise DatasetSizeReached

    def on_molecules(items):
        for smiles, conformers in items:
            all_smiles.append(smiles)
            pending.extend(conformers if n_conformers is None else conformers[:n_conformers])
        while len(pending) >= args.chunk_size:
            featurize(pending[:args.chunk_size])
            del pending[:args.chunk_size]

    try:
        with open(raw_data_file, 'rb') as f:
            StreamingListUnpickler(f, on_molecules).load()
        if pending:
            featurize(pending)
    except DatasetSizeReached:
        pass
    progress.close()

    # get number of atoms in every data point
    n_atoms_list = [ x.shape[0] for x in all_positions ]
    n_bonds_list = [ x.shape[0] for x in all_bond_idxs ]

    # convert n_atoms_list and n_bonds_list to tensors
    n_atoms_list = torch.tensor(n_atoms_list)
    n_bonds_list = torch.tensor(n_bonds_list)

    # concatenate all_positions and all_features into single arrays
    all_positions = torch.concatenate(all_positions, dim=0)
    all_atom_types = torch.concatenate(all_atom_types, dim=0)
    all_atom_charges = torch.concatenate(all_atom_charges, dim=0)
    all_bond_types = torch.concatenate(all_bond_types, dim=0)
    all_bond_idxs = torch.concatenate(all_bond_idxs, dim=0)

    # create an array of indicies to keep track of the start_idx and end_idx of each molecule's node features
    node_idx_array = torch.zeros((len(n_atoms_list), 2), dtype=torch.int32)
    node_idx_array[:, 1] = torch.cumsum(n_atoms_list, dim=0)
    node_idx_array[1:, 0] = node_idx_array[:-1, 1]

    # create an array of indicies to keep track of the start_idx and end_idx of each molecule's edge features
    edge_idx_array = torch.zeros((len(n_bonds_list), 2), dtype=torch.int32)
    edge_idx_array[:, 1] = torch.cumsum(n_bonds_list, dim=0)
    edge_idx_array[1:, 0] = edge_idx_array[:-1, 1]

    all_positions = all_positions.type(torch.float32)
    all_atom_charges = all_atom_charges.type(torch.int32)
    all_bond_idxs = all_bond_idxs.type(torch.int32)

    # create a dictionary to store all the data
    data_dict = {
        'smiles': all_smiles,
        'positions': all_positions,
        'atom_types': all_atom_types,
        'atom_charges': all_atom_charges,
        'bond_types': all_bond_types,
        'bond_idxs': all_bond_idxs,
        'node_idx_array': node_idx_array,
        'edge_idx_array': edge_idx_array,
    }

    # save the data
    torch.save(data_dict, output_file)

    # compute the marginal distribution of atom types, p(a)
    p_a = all_atom_types.sum(dim=0)
    p_a = p_a / p_a.sum()

    # compute the conditional distribution of charges given atom type, p(c|a)
    p_c_given_a = compute_p_c_given_a(all_atom_charges, all_atom_types, config['dataset']['atom_map'])

    # compute the marginal distribution of bond types, p(e)
    p_e = all_bond_order_counts / all_bond_order_counts.sum()

    # compute the marginal distirbution of charges, p(c)
    charge_vals, charge_counts = torch.unique(all_atom_charges, return_counts=True)
    p_c = torch.zeros(6, dtype=torch.float32)
    for c_val, c_count in zip(charge_vals, charge_counts):
        p_c[c_val+2] = c_count
    p_c = p_c / p_c.sum()

    # save p(a), p(e), p(c) and p(c|a) to a file
    marginal_dists_file = output_dir / f'{args.split_file.stem}_marginal_dists.pt'
    torch.save((p_a, p_c, p_e, p_c_given_a), marginal_dists_file)


    # create histogram of number of atoms
    if full_dataset:
        n_atoms, counts = torch.unique(n_atoms_list, return_counts=True)
        histogram_file = output_dir / f'{args.split_file.stem}_n_atoms_histogram.pt'
        torch.save((n_atoms, counts), histogram_file)


    # write all_smiles to its own file if we are processing the full dataset
    if full_dataset:
        smiles_file = output_dir / f'{args.split_file.stem}_smiles.pkl'
        with open(smiles_file, 'wb') as f:
            pickle.dump(all_smiles, f)

    # print failure counts to console and also write them to a file
    print(f"Failed to process {failed_molecules} molecules")
    for k, v in failure_counts.items():
        print(f"failure mode: {k}, {v} molecules")
    failure_counts_file = output_dir / f'{args.split_file.stem}_failure_counts.json'
    with open(failure_counts_file, 'w') as f:
        json.dump(failure_counts, f)

    # convert unique valencies to a dict representation
    if unique_valencies.shape[1] == 3:
        unique_valencies_dict = build_kekulized_valency_dict(unique_valencies)
    elif unique_valencies.shape[1] == 4:
        unique_valencies_dict = build_explicit_arom_valency_dict(unique_valencies)
    else:
        raise ValueError(f"unique valencies has shape {unique_valencies.shape}, expected 3 or 4")
    
    explicit_aromaticity = config['mol_fm'].get('explicit_aromaticity', False)
    if explicit_aromaticity:
        name_str = 'aromatic'
    else:
        name_str = 'kekulized'

    # write unique valencies to a file
    valencies_file = output_dir / f'{args.split_file.stem}_valencies_{name_str}.json'
    with open(valencies_file, 'w') as f:
        json.dump(unique_valencies_dict, f)



