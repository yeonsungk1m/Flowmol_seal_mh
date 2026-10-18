import argparse
from distutils.util import strtobool

def register_hyperparameter_args(p: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """Register hyperparameter arguments for the model."""

    p.add_argument('--batch_size', type=int, default=None)
    p.add_argument('--max_edges', type=int, default=None)
    p.add_argument('--devices', type=int, default=None, help='override trainer_args.devices (e.g. 2 for 2+2 packing)')
    p.add_argument('--lr', type=float, default=None)
    p.add_argument('--warmup_length', type=float, default=None)

    p.add_argument('--name', type=str, default=None, help='name of the run')
    p.add_argument('--scprop', type=float, default=None, help='Proportion of training steps using SC module')
    p.add_argument('--distort_p', type=float, default=None, help='Probability of distorting node positions during training')
    p.add_argument('--distort_t', type=float, default=None, help='Time threshold for applying distortion during training')
    p.add_argument('--fake_atom_p', type=float, default=None, help='Probability of adding fake atoms during training')
    p.add_argument('--fake_atom_std', type=float, default=None, help='Standard deviation of noise added to fake atom positions during training')

    # hyperparams which can be set for each feature
    feats = ['x', 'a', 'c', 'e']
    for feat in feats:
        p.add_argument(f'--{feat}_loss_weight', type=float, default=None)
        p.add_argument(f'--{feat}_cos_param', type=float, default=None, help='cosine parameter for interpolation schedule')

    # prior parameters
    p.add_argument('--ot_node_feats', type=str, default=None, help='whether to solve assignment problem on node features, true or false')
    p.add_argument('--rotate_positions', type=str, default=None, help='whether to rotate positions for prior alignment, true or false')
    p.add_argument('--position_std', type=float, default=None, help='standard deviation of prior distribution for positions')
    p.add_argument('--biased_edge_prior', type=str, default=None, help='whether to use a biased edge prior, true or false')
    p.add_argument('--no_bond_prob', type=float, default=None, help='probability of no bond for biased edge prior')
    p.add_argument('--bond_order_std', type=float, default=None, help='standard deviation of noising for biased edge prior')

    # vector field configs
    p.add_argument('--n_vec_channels', type=int, default=None, help='number of vector features stored on each node')
    p.add_argument('--n_hidden_scalars', type=int, default=None, help='number of scalar features stored on each node')
    p.add_argument('--n_hidden_edge_feats', type=int, default=None, help='number of scalar features stored on each edge')
    p.add_argument('--n_recycles', type=int, default=None, help='number of times to recycle vector field convolutions')
    p.add_argument('--n_molecule_updates', type=int, default=None, help='number of times to update molecule features per recycle')
    p.add_argument('--separate_mol_updaters', type=str, default=None, help='whether to use separate position/edge update modules for each update, true or false')
    p.add_argument('--convs_per_update', type=int, default=None, help='number of convolutions to perform per molecule update')
    p.add_argument('--n_cp_feats', type=int, default=None, help='number of cross-product features computed inside GVPs')
    p.add_argument('--n_message_gvps', type=int, default=None, help='number of message passing GVPs')
    p.add_argument('--n_update_gvps', type=int, default=None, help='number of update GVPs')
    p.add_argument('--message_norm', type=str, default=None, help='how to normalize messages, number or "mean"')
    p.add_argument('--rbf_dmax', type=float, default=None, help='maximum distance for RBF kernel')
    p.add_argument('--rbf_dim', type=int, default=None, help='dimension of RBF kernel')

    # mol-fm configs
    p.add_argument('--time_scaled_loss', type=str, default=None, help='whether to scale loss by time, true or false')

    # SEAL loss-net
    p.add_argument('--seal_type', type=str, default=None, help='baseline | dynamic | static')
    p.add_argument('--seal_architecture', type=str, default=None, help='linear | graphormer | gvpgnn | megalodon')
    p.add_argument('--seal_input_mode', type=str, default=None, help='coords_only | coords_plus_gt_ace')
    p.add_argument('--seal_topology', type=str, default=None, help='complete | bonds_only')
    p.add_argument('--seal_energy_weight', type=float, default=None)
    p.add_argument('--seal_lr_loss', type=float, default=None)
    p.add_argument('--seal_margin_ratio', type=float, default=None)
    p.add_argument('--seal_margin_delta_mode', type=str, default=None, help='rmse | ff | rmse_ff')
    p.add_argument('--seal_margin_alpha', type=float, default=None)
    p.add_argument('--seal_train_mode', type=str, default=None, help='margin | regression')
    p.add_argument('--seal_loss_head_mode', type=str, default=None, help='scalar (default) | multihead')
    p.add_argument('--seal_margin_base_mode', type=str, default=None, help='hinge | cali (margin only)')
    p.add_argument('--seal_margin_cali_beta', type=float, default=None)
    p.add_argument('--seal_ff_beta', type=float, default=None)
    p.add_argument('--seal_ff_warmup_epochs', type=float, default=None)
    p.add_argument('--seal_ff_fail_rate_disable', type=float, default=None)
    p.add_argument('--seal_anneal', type=str, default=None, help='anneal energy weight, true or false')
    p.add_argument('--seal_conf_weighting', type=str, default=None, help='ema | hedge')
    p.add_argument('--seal_conf_hedge_eta', type=float, default=None, help='Hedge step size; ignored for ema')
    p.add_argument('--seal_conf_probe_interval', type=float, default=None, help='epochs between weight probes')
    p.add_argument('--seal_conf_probe_max_batches', type=int, default=None, help='val batches per rank per probe')
    p.add_argument('--seal_conf_warmup_epochs', type=float, default=None, help='skip weight probes before this epoch_exact')
    p.add_argument(
        '--seal_trunk_mode', type=str, default=None,
        help='gvpgnn multihead trunk: shared (default) | independent | branched',
    )
    p.add_argument(
        '--seal_branch_depth', type=int, default=None,
        help='branched trunk: per-head GVP layers. Shared layers = n_layers - this. Default 2.',
    )
    p.add_argument(
        '--seal_branch_scalar_size', type=int, default=None,
        help='branched trunk: per-head scalar width. Vector channels stay at the trunk width. Default 64.',
    )
    p.add_argument(
        '--seal_multihead_scale_mode', type=str, default=None,
        help='multihead target divisor s_k: running_mean (default) | fixed (multihead_margin_scales)',
    )




def merge_config_and_args(config: dict, args: argparse.Namespace) -> dict:
    """Merge the model configuration with the command line arguments."""

    # hyperparameters for training
    if args.batch_size is not None:
        config['training']['batch_size'] = args.batch_size

    if args.lr is not None:
        config['lr_scheduler']['base_lr'] = args.lr

    if args.warmup_length is not None:
        config['lr_scheduler']['warmup_length'] = args.warmup_length

    if args.max_edges is not None:
        config['training']['max_num_edges'] = args.max_edges

    if getattr(args, 'devices', None) is not None:
        config['training']['trainer_args']['devices'] = args.devices

    # hyperparams which can be set for each feature
    feats = ['x', 'a', 'c', 'e']
    for feat in feats:
        if getattr(args, f'{feat}_loss_weight') is not None:
            config['mol_fm']['total_loss_weights'][feat] = getattr(args, f'{feat}_loss_weight')

        if getattr(args, f'{feat}_cos_param') is not None:
            config['interpolant_scheduler']['cosine_params'][feat] = getattr(args, f'{feat}_cos_param')

    if getattr(args, 'name') is not None:
        config['wandb']['name'] = getattr(args, 'name')

    if getattr(args, 'scprop') is not None:
        config['vector_field']['scprop'] = getattr(args, 'scprop')

    if getattr(args, 'distort_p') is not None:
        config['mol_fm']['distort_p'] = getattr(args, 'distort_p')

    if getattr(args, 'distort_t') is not None:
        config['mol_fm']['distort_t'] = getattr(args, 'distort_t')

    if getattr(args, 'fake_atom_p') is not None:
        config['mol_fm']['fake_atom_p'] = getattr(args, 'fake_atom_p')

    if getattr(args, 'fake_atom_std') is not None:
        config['mol_fm']['fake_atom_std'] = getattr(args, 'fake_atom_std')

    # prior parameters which are boolean
    for arg in ['ot_node_feats', 'rotate_positions', 'biased_edge_prior']:
        if getattr(args, arg) is not None:
            config['mol_fm']['prior_config'][arg] = strtobool(getattr(args, arg))

    # prior parameters which are numeric
    for arg in ['position_std', 'no_bond_prob', 'bond_order_std']:
        if getattr(args, arg) is not None:
            config['mol_fm']['prior_config'][arg] = getattr(args, arg)

    # vector field configs which are boolean
    for arg in ['separate_mol_updaters']:
        if getattr(args, arg) is not None:
            config['vector_field'][arg] = strtobool(getattr(args, arg))

    # vector field configs which are numeric
    for arg in ['n_vec_channels', 'n_hidden_scalars', 'n_hidden_edge_feats', 'n_recycles', 'n_molecule_updates', 'convs_per_update', 'n_cp_feats', 'n_message_gvps', 'n_update_gvps', 'rbf_dim', 'rbf_dmax']:
        if getattr(args, arg) is not None:
            config['vector_field'][arg] = getattr(args, arg)

    # message norm parameter
    if args.message_norm is not None:
        message_norm = args.message_norm
        if message_norm.isnumeric():
            message_norm = float(message_norm)
        config['vector_field']['message_norm'] = message_norm

    # mol-fm configs
    if args.time_scaled_loss is not None:
        config['mol_fm']['time_scaled_loss'] = strtobool(args.time_scaled_loss)

    seal_arg_map = {
        'seal_type': 'type',
        'seal_architecture': 'architecture',
        'seal_input_mode': 'input_mode',
        'seal_topology': 'topology',
        'seal_energy_weight': 'energy_weight',
        'seal_lr_loss': 'lr_loss',
        'seal_margin_ratio': 'margin_ratio',
        'seal_margin_delta_mode': 'margin_delta_mode',
        'seal_margin_alpha': 'margin_alpha',
        'seal_train_mode': 'train_mode',
        'seal_loss_head_mode': 'loss_head_mode',
        'seal_margin_base_mode': 'margin_base_mode',
        'seal_margin_cali_beta': 'margin_cali_beta',
        'seal_ff_beta': 'ff_beta',
        'seal_ff_warmup_epochs': 'ff_warmup_epochs',
        'seal_ff_fail_rate_disable': 'ff_fail_rate_disable',
        'seal_conf_weighting': 'conf_weighting',
        'seal_conf_hedge_eta': 'conf_hedge_eta',
        'seal_conf_probe_interval': 'conf_probe_interval',
        'seal_conf_probe_max_batches': 'conf_probe_max_batches',
        'seal_conf_warmup_epochs': 'conf_warmup_epochs',
        'seal_trunk_mode': 'trunk_mode',
        'seal_branch_depth': 'branch_depth',
        'seal_branch_scalar_size': 'branch_scalar_size',
        'seal_multihead_scale_mode': 'multihead_scale_mode',
    }
    if any(getattr(args, k, None) is not None for k in seal_arg_map) or getattr(args, 'seal_anneal', None) is not None:
        config['mol_fm'].setdefault('seal_config', {})
    for arg_name, cfg_key in seal_arg_map.items():
        val = getattr(args, arg_name, None)
        if val is not None:
            config['mol_fm']['seal_config'][cfg_key] = val
    if getattr(args, 'seal_anneal', None) is not None:
        config['mol_fm']['seal_config']['anneal'] = strtobool(args.seal_anneal)

    return config
    

