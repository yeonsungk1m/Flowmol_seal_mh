from flowmol.models.flowmol import FlowMol
from pathlib import Path
import yaml
from flowmol.data_processing.data_module import MoleculeDataModule
from copy import deepcopy

# configs/ at the repo root; ``includes`` entries are resolved against it.
CONFIG_ROOT = Path(__file__).resolve().parents[3] / 'configs'


def _deep_merge(base: dict, override: dict) -> dict:
    """Recursive dict merge; values in ``override`` win, lists are replaced."""
    out = deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = deepcopy(value)
    return out


def read_config_file(config_file: Path) -> dict:
    """Load a YAML config. ``includes: [data/qm9, tasknet/flowmol, ...]`` loads those files
    (relative to configs/, ``.yaml`` optional) first, in order; this file's own keys win."""
    with open(config_file, 'r') as f:
        config = yaml.load(f, Loader=yaml.FullLoader) or {}
    merged = {}
    for include in config.pop('includes', None) or []:
        merged = _deep_merge(merged, read_config_file(_include_path(include)))
    return _deep_merge(merged, config)


def _include_path(include: str) -> Path:
    path = CONFIG_ROOT / include
    return path if path.suffix in ('.yaml', '.yml') else path.with_suffix('.yaml')


def config_pieces(config_file: Path) -> dict:
    """The pieces an experiment file is built from, one dict each: ``experiment`` (the file as
    written) and one per included folder (``data``, ``tasknet``, ``lossnet``), each with its own
    includes resolved."""
    with open(config_file, 'r') as f:
        experiment = yaml.load(f, Loader=yaml.FullLoader) or {}
    pieces = {'experiment': experiment}
    for include in experiment.get('includes') or []:
        kind = Path(include).parts[0]
        pieces[kind] = _deep_merge(pieces.get(kind, {}), read_config_file(_include_path(include)))
    return pieces


def apply_overrides(config: dict, overrides) -> dict:
    """Apply ``key.sub.key=value`` overrides (value parsed as YAML)."""
    for item in overrides or []:
        key, _, raw = item.partition('=')
        if not key or not _:
            raise ValueError(f'override must look like key.path=value, got {item!r}')
        value = yaml.safe_load(raw)
        # YAML 1.1 reads on/off/yes/no as booleans; option values like conf_mode=off are strings.
        if isinstance(value, bool) and raw.strip().lower() not in ('true', 'false'):
            value = raw
        node = config
        parts = key.split('.')
        for part in parts[:-1]:
            if node.get(part) is None:
                node[part] = {}
            node = node[part]
        node[parts[-1]] = value
    return config


def tasknet_name(config: dict) -> str:
    return str(config['mol_fm'].get('tasknet', 'flowmol')).lower()

def model_from_config(config: dict, seed_ckpt: Path = None) -> FlowMol:

    atom_type_map = config['dataset']['atom_map']

    # get the sample interval (how many epochs between drawing/evaluating)
    sample_interval = config['training']['evaluation']['sample_interval']
    mols_to_sample = config['training']['evaluation']['mols_to_sample']


    # get the filepath of the n_atoms histogram
    processed_data_dir = Path(config['dataset']['processed_data_dir'])
    n_atoms_hist_filepath = processed_data_dir / 'train_data_n_atoms_histogram.pt'
    marginal_dists_file = processed_data_dir / 'train_data_marginal_dists.pt'

    if seed_ckpt is not None:
        model = FlowMol.load_from_checkpoint(seed_ckpt, 
                                            atom_type_map=atom_type_map,
                                            n_atoms_hist_file=n_atoms_hist_filepath,
                                            marginal_dists_file=marginal_dists_file,
                                            sample_interval=sample_interval,
                                            n_mols_to_sample=mols_to_sample,
                                            vector_field_config=config.get('vector_field', {}),  # FlowMol-only sections
                                            interpolant_scheduler_config=config.get('interpolant_scheduler', {}),
                                            lr_scheduler_config=config.get('lr_scheduler', {}),
                                            megalodon_config=config.get('megalodon'),
                                            **config['mol_fm'])
    else:
        model = FlowMol(atom_type_map=atom_type_map, 
                        n_atoms_hist_file=n_atoms_hist_filepath,
                        marginal_dists_file=marginal_dists_file,
                        sample_interval=sample_interval,
                        n_mols_to_sample=mols_to_sample,
                        vector_field_config=config.get('vector_field', {}),  # FlowMol-only sections
                        interpolant_scheduler_config=config.get('interpolant_scheduler', {}),
                        lr_scheduler_config=config.get('lr_scheduler', {}),
                        megalodon_config=config.get('megalodon'),
                        **config['mol_fm'])
    
    return model

def data_module_from_config(config: dict) -> MoleculeDataModule:
    batch_size = config['training']['batch_size']
    num_workers = config['training']['num_workers']

    try:
        max_num_edges = config['training']['max_num_edges']
    except KeyError:
        max_num_edges = None

    try:
        fake_atom_p = config['mol_fm']['fake_atom_p']
    except KeyError:
        fake_atom_p = 0.0
    if tasknet_name(config) != 'flowmol':
        fake_atom_p = 0.0  # fake atoms are a FlowMol feature; other task-nets ignore the setting

    try:
        fake_atom_std = config['mol_fm']['fake_atom_std']
    except KeyError:
        fake_atom_std = 1.0

    # determine if we are doing distributed training
    if config['training']['trainer_args']['devices'] > 1:
        distributed = True
    else:
        distributed = False

    dataset_config = config['dataset']
    dataset_config = deepcopy(dataset_config)
    dataset_config['fake_atom_p'] = fake_atom_p
    dataset_config['fake_atom_std'] = fake_atom_std
    dataset_config['explicit_aromaticity'] = config['mol_fm'].get('explicit_aromaticity', False)

    data_module = MoleculeDataModule(dataset_config=dataset_config,
                                     dm_prior_config=config['mol_fm']['prior_config'],
                                     max_num_edges=max_num_edges,
                                     batch_size=batch_size, 
                                     num_workers=num_workers, 
                                     distributed=distributed)
    
    return data_module