import argparse
import os
import torch
from pathlib import Path
import pytorch_lightning as pl
from pytorch_lightning import seed_everything
from flowmol.models.flowmol import FlowMol
from flowmol.analysis.molecule_builder import SampledMolecule
from flowmol.analysis.metrics import SampleAnalyzer
from typing import List
from rdkit import Chem
from flowmol.model_utils.load import read_config_file
from flowmol.model_utils.find_best_checkpoint import find_best_checkpoint
from evaluation.conditional import conditioning_batches, conditioning_dataset, conformer_rmsd
import pickle
import math
import time
import numpy as np
import sys
from tqdm import tqdm

def parse_args():
    p = argparse.ArgumentParser(description='Testing Script')
    p.add_argument('--model_dir', type=Path, help='Path to model directory', default=None)
    p.add_argument('--checkpoint', type=Path, help='Path to checkpoint file', default=None)
    p.add_argument('--use_best', action='store_true',
                   help='With --model_dir, evaluate the val-best checkpoint (monitor=val_total_loss) instead of last.ckpt')
    p.add_argument('--output_file', type=Path, help='Path to output file', default=None)

    p.add_argument('--n_mols', type=int, default=100, help='The number of molecules to generate.')
    p.add_argument('--n_atoms_per_mol', type=int, default=None, help="The number of atoms in every molecule. If None, the number of atoms will be sampled independently for each molecule from the training data distribution.")
    p.add_argument('--n_timesteps', type=int, default=None, help="Integration steps. Default: the model's own (FlowMol 250, Megalodon interpolant.timesteps)")
    p.add_argument('--cond_split', type=str, default=None, choices=['train', 'val', 'test'],
                   help='Conditional generation: take the given features (mol_fm.cond_feats) from this '
                        'split and generate the rest, reporting RMSD to each molecule\'s reference conformer. '
                        'With --cond_feats this also works on an unconditional checkpoint (zero-shot).')
    p.add_argument('--cond_feats', type=str, default=None,
                   help='Comma-separated features to condition on (e.g. a,c,e), overriding the checkpoint. '
                        'For sampling from a checkpoint trained without cond_feats.')
    # p.add_argument('--visualize', action='store_true', help='Visualize the sampled trajectories')
    p.add_argument('--xt_traj', action='store_true', help='Save the x-t trajectory of the sampled molecules')
    p.add_argument('--ep_traj', action='store_true', help='Save the endpoint trajectory of the sampled molecules')
    p.add_argument('--metrics', action='store_true', help='Compute metrics on the sampled molecules')
    p.add_argument('--energy_div', action='store_true',
                   help='Also compute MMFF energy JS divergence vs processed_data_dir/energy_dist.npz')
    p.add_argument('--max_batch_size', type=int, default=128, help='Maximum batch size for sampling molecules')
    p.add_argument('--baseline_comparison', action='store_true', help='Whether these samples are for comparison to the baseline. If true, output format will be different.')
    # p.add_argument('--temp', type=float, default=1.0, help='Temperature for sampling categorical features')

    p.add_argument('--stochasticity', type=float, default=None, help='Stochasticity for sampling molecules, only applies to models using CTMC')
    p.add_argument('--hc_thresh', type=float, default=None, help='High confidence threshold for purity sampling, only applies to models using CTMC')
    
    p.add_argument('--reos_raw', action='store_true')

    p.add_argument('--seed', type=int, default=None)
    p.add_argument('--n_subsets', type=int, default=None, 
                  help='Number of subsets to divide molecules into for confidence interval calculation')
    p.add_argument('--wandb', action='store_true',
                   help='Log metrics to the training W&B run from config.yaml (resume by id)')
    p.add_argument('--wandb_prefix', type=str, default='final_eval',
                   help='Metric key prefix when logging to W&B (default: final_eval)')

    args = p.parse_args()

    if args.model_dir is not None and args.checkpoint is not None:
        raise ValueError('only specify model_dir or checkpoint but not both')
    
    if args.model_dir is None and args.checkpoint is None:
        raise ValueError('must specify model_dir or checkpoint')

    if args.use_best and args.model_dir is None:
        raise ValueError('--use_best requires --model_dir')

    if args.hc_thresh is not None:
        if args.hc_thresh < 0 or args.hc_thresh > 1:
            raise ValueError('hc_thresh must be on the interval [0, 1]')

    if args.cond_feats is not None and args.cond_split is None:
        raise ValueError('--cond_feats needs --cond_split')

    return args


if __name__ == "__main__":

    # parse arguments
    args = parse_args()

    # if trajectories are requested in either format, set visualize to True
    if args.xt_traj or args.ep_traj:
        visualize = True
    else:
        visualize = False

    # set seed
    if args.seed is not None:
        seed_everything(args.seed)

    # get model directory and checkpoint file
    best_val_score = None
    if args.model_dir is not None:
        model_dir = args.model_dir
        if args.use_best:
            checkpoint_file, best_val_score = find_best_checkpoint(model_dir / 'checkpoints')
            print(f'Using best checkpoint: {checkpoint_file} (monitored score={best_val_score:.6f})')
        else:
            checkpoint_file = args.model_dir / 'checkpoints' / 'last.ckpt'
    elif args.checkpoint is not None:
        model_dir = args.checkpoint.parent.parent
        checkpoint_file = args.checkpoint

    # set device to cuda:0 if available otherwise cpu
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')

    # load model (map_location so GPU-trained ckpts load on CPU)
    load_kwargs = {}
    if args.cond_feats is not None:
        # Zero-shot: an unconditional checkpoint sampled with some features held at their given value.
        load_kwargs['cond_feats'] = [f.strip() for f in args.cond_feats.split(',') if f.strip()]
    model = FlowMol.load_from_checkpoint(checkpoint_file, map_location=device, **load_kwargs)

    # get config file
    config_file = model_dir / 'config.yaml'

    # read config file
    config = read_config_file(config_file)

    # move model to device
    model = model.to(device)

    # set model to eval mode
    model.eval()

    # compute the number of batches
    n_batches = math.ceil(args.n_mols / args.max_batch_size)

    molecules = []
    conformer_rmsds = []
    start = time.time()
    # Same bar as training (stdout): molecules generated / n_mols and molecules per second.
    pbar = tqdm(total=args.n_mols, desc='Sampling', unit='mol', file=sys.stdout)

    if args.cond_split is not None:
        if not model.cond_feats:
            raise ValueError('--cond_split needs a model with cond_feats (pass --cond_feats for a '
                             'checkpoint trained without them)')
        dataset = conditioning_dataset(config, args.cond_split)
        print(f'conditioning on {args.cond_split} split ({len(dataset)} molecules), '
              f'given features: {list(model.cond_feats)}')
        for cond_graph, refs in conditioning_batches(dataset, args.n_mols, args.max_batch_size, device):
            batch_molecules: List[SampledMolecule] = model.sample(
                cond_graph=cond_graph,
                device=device,
                n_timesteps=args.n_timesteps,
                xt_traj=args.xt_traj,
                ep_traj=args.ep_traj,
                stochasticity=args.stochasticity,
                high_confidence_threshold=args.hc_thresh,
            )
            for mol, ref in zip(batch_molecules, refs):
                conformer_rmsds.append(conformer_rmsd(mol.positions, ref))
            molecules.extend(batch_molecules)
            pbar.update(len(batch_molecules))
        n_batches = 0

    for batch_idx in range(n_batches):

        n_mols_needed = args.n_mols - len(molecules)
        batch_size = min(n_mols_needed, args.max_batch_size)

        if args.n_atoms_per_mol is None:
            batch_molecules: List[SampledMolecule]  = model.sample_random_sizes(
                batch_size, 
                device=device, 
                n_timesteps=args.n_timesteps, 
                xt_traj=args.xt_traj,
                ep_traj=args.ep_traj,
                stochasticity=args.stochasticity,
                high_confidence_threshold=args.hc_thresh,
            )
        else:
            n_atoms = torch.full((batch_size,), args.n_atoms_per_mol, dtype=torch.long, device=device)
            batch_molecules: List[SampledMolecule] = model.sample(
                n_atoms, 
                device=device, 
                n_timesteps=args.n_timesteps, 
                xt_traj=args.xt_traj,
                ep_traj=args.ep_traj,
                stochasticity=args.stochasticity,
                high_confidence_threshold=args.hc_thresh,
                )

        molecules.extend(batch_molecules)
        pbar.update(len(batch_molecules))
    pbar.close()
    end = time.time()
    sampling_time = end - start

    # get output file
    if args.output_file is not None:
        output_file = args.output_file
    elif args.baseline_comparison:
        output_file = model_dir / 'samples' / f'{model_dir.name}_baseline_comparison.pkl'
    else:
        output_file = model_dir / 'samples' / 'sampled_mols.sdf'
    output_file.parent.mkdir(parents=True, exist_ok=True)

    # handle the case where we are sampling molecules for comparison to the baseline
    if args.baseline_comparison:
        print(f'Writing molecules to {output_file}')
        rdkit_mols = [ m.rdkit_mol for m in molecules ]
        with open(output_file, 'wb') as f:
            pickle.dump((rdkit_mols, sampling_time), f)
        exit()

    # compute metrics if necessary
    if args.metrics:
        processed_data_dir = config['dataset']['processed_data_dir']
        sample_analyzer = SampleAnalyzer(processed_data_dir=Path(processed_data_dir), pb_energy=True)
        
        # Add subset-based metric calculation
        if args.n_subsets is not None and args.n_subsets > 1:
            mols_per_subset = len(molecules) / args.n_subsets
            subset_metrics = []
            for i in range(args.n_subsets):
                start_idx = int(i * mols_per_subset)
                end_idx = min(int(start_idx + mols_per_subset), len(molecules))
                subset_metrics.append(
                    sample_analyzer.analyze(
                        molecules[start_idx:end_idx],
                        energy_div=args.energy_div,
                        posebusters=True,
                        functional_validity=True
                    )
                )
            
            metrics = {}
            for key in subset_metrics[0].keys():
                vals = np.array([d[key] for d in subset_metrics])
                mean = vals.mean()
                std = vals.std()
                count = vals.shape[0]
                ci95 = 1.96 * std / math.sqrt(count)
                metrics[key] = mean
                metrics[f'{key}_ci95'] = ci95
        else:
            metrics = sample_analyzer.analyze(
                molecules,
                energy_div=args.energy_div,
                posebusters=True,
                functional_validity=True
            )

        # Conditional runs: how far the generated conformer is from the reference one, in the same
        # subsets as the other metrics (atom order is shared, so this is a plain Kabsch RMSD).
        if conformer_rmsds:
            rmsds = np.array(conformer_rmsds)
            if args.n_subsets is not None and args.n_subsets > 1:
                per_subset = np.array([
                    rmsds[int(i * mols_per_subset):min(int(i * mols_per_subset + mols_per_subset), len(rmsds))].mean()
                    for i in range(args.n_subsets)
                ])
                metrics['conformer_rmsd'] = per_subset.mean()
                metrics['conformer_rmsd_ci95'] = 1.96 * per_subset.std() / math.sqrt(per_subset.shape[0])
            else:
                metrics['conformer_rmsd'] = rmsds.mean()
            metrics['conformer_rmsd_median'] = float(np.median(rmsds))
            rmsd_file = output_file.parent / f'{output_file.stem}_conformer_rmsd.npy'
            np.save(rmsd_file, rmsds)
            print(f'Writing per-molecule conformer RMSD to {rmsd_file}')

        # PoseBusters: PB-Valid is an AND over the checks below, so one failing check can move it on
        # its own. Report each check next to it instead of only the combined number.
        pb_checks = [k for k in metrics if k.startswith('pb_') and not k.endswith('_ci95') and k != 'pb_valid']
        if pb_checks:
            print('\nPoseBusters, pass rate per check (PB-Valid passes all of them):')
            for key in pb_checks + ['pb_valid']:
                ci = metrics.get(f'{key}_ci95')
                ci_txt = f' +/- {ci * 100:.2f}' if ci is not None else ''
                name = 'PB-Valid (all checks)' if key == 'pb_valid' else key[len('pb_'):]
                print(f'  {name:34s} {metrics[key] * 100:7.3f}%{ci_txt}')
            print()

        metrics_txt_file = output_file.parent / f'{output_file.stem}_metrics.txt'
        metrics_pkl_file = output_file.parent / f'{output_file.stem}_metrics.pkl'


        print(f'Writing metrics to {metrics_txt_file} and {metrics_pkl_file}')
        with open(metrics_txt_file, 'w') as f:
            for k, v in metrics.items():
                f.write(f'{k}: {v}\n')
            f.write(f'checkpoint: {checkpoint_file}\n')
            if best_val_score is not None:
                f.write(f'best_monitor_score: {best_val_score}\n')
            f.write(f'sampling_time_sec: {sampling_time}\n')
            f.write(f'device: {device}\n')
            f.write(f'n_mols: {args.n_mols}\n')
            f.write(f'n_timesteps: {args.n_timesteps}\n')
        with open(metrics_pkl_file, 'wb') as f:
            pickle.dump(metrics, f)

        if args.wandb:
            import wandb

            wb = config.get('wandb', {})
            run_id = wb.get('id') or config.get('run_id')
            project = wb.get('project') or os.environ.get('WANDB_PROJECT', 'flowmol')
            entity = wb.get('entity') or os.environ.get('WANDB_ENTITY')
            mode = os.environ.get('WANDB_MODE', wb.get('mode', 'online'))

            init_kwargs = {
                'project': project,
                'id': run_id,
                'resume': 'allow',
                'mode': mode,
                'settings': wandb.Settings(_save_requirements=False),
            }
            if entity:
                init_kwargs['entity'] = entity
            if run_id is None:
                init_kwargs.pop('id')
                init_kwargs['resume'] = False
                init_kwargs['name'] = f"eval_{model_dir.name}"
                print('No wandb run id in config; starting a new eval run')
            else:
                print(f'Resuming wandb run entity={entity} project={project} id={run_id}')

            run = wandb.init(**init_kwargs)
            log_payload = {f'{args.wandb_prefix}/{k}': v for k, v in metrics.items()}
            log_payload[f'{args.wandb_prefix}/sampling_time_sec'] = sampling_time
            log_payload[f'{args.wandb_prefix}/n_mols'] = args.n_mols
            log_payload[f'{args.wandb_prefix}/n_timesteps'] = args.n_timesteps
            log_payload[f'{args.wandb_prefix}/checkpoint'] = str(checkpoint_file)
            if best_val_score is not None:
                log_payload[f'{args.wandb_prefix}/val_total_loss'] = best_val_score
            wandb.log(log_payload)
            if metrics_txt_file.exists():
                wandb.save(str(metrics_txt_file), base_path=str(output_file.parent))
            if metrics_pkl_file.exists():
                wandb.save(str(metrics_pkl_file), base_path=str(output_file.parent))
            print(f'Logged {len(log_payload)} metrics to wandb run {run.id}')
            wandb.finish()

        if args.reos_raw:
            reos_raw_file = output_file.parent / f'{output_file.stem}_reos_and_rings.pkl'
            reos_raw = sample_analyzer.reos_and_rings(molecules, return_raw=True)
            print(f'Writing REOS raw data to {reos_raw_file}')
            with open(reos_raw_file, 'wb') as f:
                pickle.dump(reos_raw, f)

    # check that output file is an sdf file
    if output_file.suffix != '.sdf':
        raise ValueError('output file must be an sdf file')
    
    if not visualize:
        # print the output_file
        print(f'Writing molecules to {output_file}')
        
        # write molecules to sdf file
        sdf_writer = Chem.SDWriter(str(output_file))
        sdf_writer.SetKekulize(False)
        for mol in molecules:
            rdkit_mol = mol.rdkit_mol
            if rdkit_mol is not None:
                sdf_writer.write(rdkit_mol)
        sdf_writer.close()
    else:
        print('Trajectories requested, writing a seprate output file for each molecule trajectory')
        for mol_idx, mol in enumerate(molecules):

            # write x-t trajectory if requested
            if args.xt_traj:
                mol_output_file = output_file.parent / f'{output_file.stem}_{mol_idx}_xt{output_file.suffix}'
                # print(f'Writing molecule {mol_idx} to {mol_output_file}')

                sdf_writer = Chem.SDWriter(str(mol_output_file))
                sdf_writer.SetKekulize(False)
                for traj_mol in mol.traj_mols:
                    try:
                        sdf_writer.write(traj_mol)
                    except Exception as e:
                        print(e)
                        continue
                sdf_writer.close()
            

            # write endpoint trajectory if requested
            if args.ep_traj:
                mol_output_file = output_file.parent / f'{output_file.stem}_{mol_idx}_ep{output_file.suffix}'
                # print(f'Writing molecule {mol_idx} to {mol_output_file}')

                sdf_writer = Chem.SDWriter(str(mol_output_file))
                sdf_writer.SetKekulize(False)
                for traj_mol in mol.ep_traj_mols:
                    try:
                        sdf_writer.write(traj_mol)
                    except Exception as e:
                        print(e)
                        continue
                sdf_writer.close()

        print(f'All molecules written to {output_file.parent}')


