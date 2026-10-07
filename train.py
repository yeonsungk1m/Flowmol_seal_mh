import argparse
from pathlib import Path
import yaml
import dgl
from torch.utils.data import DataLoader
import pytorch_lightning as pl
from pytorch_lightning.callbacks import LearningRateMonitor, TQDMProgressBar
from pytorch_lightning.callbacks.progress.tqdm_progress import Tqdm, convert_inf
from pytorch_lightning import seed_everything
from pytorch_lightning.loggers import WandbLogger
from pytorch_lightning.utilities import rank_zero_only
import wandb
import dgl
import sys
import os
import logging
import faulthandler
import signal

# A run that looks stuck: `scancel --signal=USR2 <jobid>` prints every thread's stack to
# stderr and keeps running. (Lightning keeps SIGUSR1 for Slurm requeueing.)
faulthandler.register(signal.SIGUSR2, all_threads=True)

# Match pose_estimation_experiment: avoid wandb 0.16.x METADATA crash
os.environ.setdefault('WANDB__SAVE_REQUIREMENTS', 'false')
# Lightning checkpoints store pathlib.PosixPath (and other non-tensor objects).
# Torch 2.6+ defaults torch.load to weights_only=True, which refuses them.
# These files are written by this script, so load them the old way.
os.environ.setdefault('TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD', '1')


class _HideLightningNotices(logging.Filter):
    """Drop Lightning's tensor-core precision hint and per-rank device line from the logs.
    Float32 matmul precision stays at PyTorch's default."""
    def filter(self, record):
        return not record.getMessage().startswith(("You are using a CUDA device", "LOCAL_RANK:"))


# rank_zero_info goes through whichever rank_zero logger was imported last; cover both.
for _logger in ('pytorch_lightning.utilities.rank_zero', 'lightning_fabric.utilities.rank_zero',
                'pytorch_lightning.accelerators.cuda'):
    logging.getLogger(_logger).addFilter(_HideLightningNotices())

class LossProgressBar(TQDMProgressBar):
    """Train bar shows only total / FM / energy loss; validation and sampling results are
    printed by FlowMol (after the validation bar closes) instead of being put on the bar.

    Slurm logs are files, so every redraw is appended rather than overwritten. The overrides
    below drop Lightning's redundant redraws: the validation bar keeps one final line, the
    train bar is not redrawn after validation, and a new epoch starts with an empty postfix.
    """

    SHOWN = {'train_total_loss': 'total', 'train_fm_loss': 'fm', 'train_energy_loss': 'energy'}

    def get_metrics(self, trainer, pl_module):
        metrics = super().get_metrics(trainer, pl_module)  # also drops v_num by omission
        return {name: metrics[key] for key, name in self.SHOWN.items() if key in metrics}

    def init_validation_tqdm(self):
        # Lightning nests this bar below the train bar (position 1), which writes cursor-up
        # codes ("\x1b[A") into Slurm log files. Draw it on the train bar's line instead.
        return Tqdm(
            desc=self.validation_description,
            position=2 * self.process_position,
            disable=self.is_disabled,
            leave=True,
            dynamic_ncols=True,
            file=sys.stdout,
            bar_format=self.BAR_FORMAT,
        )

    def on_train_epoch_start(self, trainer, *_):
        self.train_progress_bar.set_description(f"Epoch {trainer.current_epoch}", refresh=False)
        self.train_progress_bar.set_postfix({}, refresh=False)
        self.train_progress_bar.reset(convert_inf(self.total_train_batches))
        self.train_progress_bar.initial = 0

    def on_train_epoch_end(self, trainer, pl_module):
        if not self.train_progress_bar.disable:
            self.train_progress_bar.set_postfix(self.get_metrics(trainer, pl_module), refresh=False)

    def on_validation_end(self, trainer, pl_module):
        self.val_progress_bar.close()
        self.reset_dataloader_idx_tracker()


# from models.ligand_edm import LigandEquivariantDiffusion
from flowmol.models.flowmol import FlowMol
from flowmol.data_processing.data_module import MoleculeDataModule
from flowmol.model_utils.sweep_config import merge_config_and_args, register_hyperparameter_args
from flowmol.model_utils.load import read_config_file, model_from_config, data_module_from_config
from flowmol.utils.ema import ExponentialMovingAverage

def parse_args():
    p = argparse.ArgumentParser(description='Training Script')
    p.add_argument('--config', type=Path, default=None)
    p.add_argument('--resume', type=Path, default=None, help='Path to run directory or checkpoint file to resume from')
    p.add_argument('--seed-model', type=Path, default=None, help='Path to a model checkpoint to seed the model with')

    # create a boolean argument for whether or not this is a debug run
    p.add_argument('--debug', action='store_true')

    p.add_argument('--seed', type=int, default=None)
    p.add_argument('--output_dir', type=Path, default=None, help='override training.output_dir; the run directory is created inside it')

    # create command line arguments for model hyperparameters
    register_hyperparameter_args(p)

    args = p.parse_args()

    if args.config is not None and args.resume is not None:
        raise ValueError('only specify a config file or a resume file but not both')

    return args


if __name__ == "__main__":
    args = parse_args()
    
    # TODO: implement resuming
    if args.resume is not None:
        # determine if we are resuming from a run directory or a checkpoint file
        if args.resume.is_dir():
            # we are resuming from a run directory
            # get the config file from the run directory
            run_dir = args.resume
            ckpt_file = str(run_dir / 'checkpoints' / 'last.ckpt')
        elif args.resume.is_file():
            run_dir = args.resume.parent.parent
            ckpt_file = str(args.resume)
        else:
            raise ValueError('resume argument must be a run directory or a checkpoint file that must already exist')
        
        config_file = run_dir / 'config.yaml'
    else:
        config_file = args.config
        ckpt_file = None


    # set seed
    if args.seed is not None:
        pl.seed_everything(args.seed)
    
    # process config file into dictionary
    config = read_config_file(config_file)

    # merge the config file with the command line arguments
    config = merge_config_and_args(config, args)
    if args.output_dir is not None:
        config['training']['output_dir'] = str(args.output_dir)
    
    # get wandb logger config
    wandb_config = config['wandb']

    # if this is a debug run, set the wandb logger mode to disabled
    if args.debug:
        wandb_config['mode'] = 'offline'
        wandb_config['name'] = 'debug_run'

    # env overrides (useful for cluster jobs)
    if os.environ.get('WANDB_PROJECT'):
        wandb_config['project'] = os.environ['WANDB_PROJECT']
    if os.environ.get('WANDB_ENTITY'):
        wandb_config['entity'] = os.environ['WANDB_ENTITY']
    if os.environ.get('WANDB_MODE'):
        wandb_config['mode'] = os.environ['WANDB_MODE']
    if os.environ.get('NO_LOGGING', '').strip() in ('1', 'true', 'True'):
        wandb_config['mode'] = 'disabled'

    # Drop empty optional keys so WandbLogger uses the logged-in default account
    for optional_key in ('entity', 'group', 'name', 'tags', 'notes'):
        if optional_key in wandb_config and wandb_config[optional_key] in (None, '', []):
            wandb_config.pop(optional_key)

    # if we are not resuming a run, generate a run_id
    if args.resume is None:
        run_id = wandb.util.generate_id()
        wandb_config['id'] = run_id
    else:
        # we are resuming a run, so get the run_id from the resume file
        run_id = config['resume']['run_id']
        wandb_config['id'] = run_id
        wandb_config['resume'] = 'must'

    # create the logging directory if it doesn't exist
    output_dir = Path(config['training']['output_dir'])
    wandb_config['save_dir'] = str(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # create wandb logger
    # wandb 0.16.x can crash on conda pkgs with malformed dist METADATA
    wandb_settings = wandb.Settings(_save_requirements=False)
    wandb_logger = WandbLogger(config=config, settings=wandb_settings, **wandb_config)
    # wandb_logger.experiment # not sure why this line is here...

    # save the config file to the run directory
    # include the run_id so we can resume this run later
    if args.resume is None and rank_zero_only.rank == 0:
        wandb_logger.experiment
        run_id = wandb_logger.experiment.id
        config['resume'] = {}
        config['resume']['run_id'] = run_id
        config['wandb']['name'] = wandb_logger.experiment.name
        run_dir = output_dir / f'{wandb_logger.experiment.name}_{run_id}'
        run_dir.mkdir(parents=True, exist_ok=True)
        print('Results are being written to: ', run_dir)
        with open(run_dir / 'config.yaml', 'w') as f:
            yaml.dump(config, f)

    # create ModelCheckpoint callback
    if rank_zero_only.rank == 0:
        checkpoints_dir = run_dir / 'checkpoints'
    else:
        checkpoints_dir = Path('/scr') / 'checkpoints'
    checkpoint_config = config['checkpointing']
    checkpoint_config['dirpath'] = str(checkpoints_dir)
    checkpoint_callback = pl.callbacks.ModelCheckpoint(**checkpoint_config)

    # create data module
    data_module: MoleculeDataModule = data_module_from_config(config)

    # create model
    model: FlowMol = model_from_config(config, seed_ckpt=args.seed_model)

    # per-epoch validation means, appended by FlowMol.on_validation_epoch_end
    if rank_zero_only.rank == 0:
        model.val_metrics_file = run_dir / 'val_metrics.csv'

    # get pl trainer config
    trainer_config = config['training']['trainer_args']

    # compute the validation interval and add arguments for the pl.Trainer object accordingly
    trainer_config['val_check_interval'] = config['training']['evaluation']['val_loss_interval']
    trainer_config['check_val_every_n_epoch'] = 1

    # if this is a debug run, set limit_train_batches to 10
    if args.debug:
        trainer_config['limit_train_batches'] = 100

    trainer_config['use_distributed_sampler'] = True

    # One GPU on one node: no DDP. flowmol3.yml asks for DDP, but a single process gains nothing
    # from it and NCCL setup has stalled jobs on some nodes.
    single_device = trainer_config.get('devices', 1) in (1, '1') and trainer_config.get('num_nodes', 1) in (1, '1')
    if single_device and str(trainer_config.get('strategy', 'auto')).startswith('ddp'):
        trainer_config['strategy'] = 'auto'

    # SEAL validation takes gradients w.r.t. coordinates (Langevin negatives, confidence probe),
    # which inference_mode forbids even under torch.enable_grad().
    seal_type = (config['mol_fm'].get('seal_config') or {}).get('type', 'baseline')
    if seal_type != 'baseline':
        trainer_config.setdefault('inference_mode', False)

    # set refresh rate for progress bar via TQDMProgressBar callback
    if args.debug:
        refresh_rate = 1
    else:
        refresh_rate = 20
    pbar_callback = LossProgressBar(refresh_rate=refresh_rate)

    callbacks = [checkpoint_callback, pbar_callback]
    if 'ema_decay' in config['training'] and config['training']['ema_decay'] > 0:
        ema = ExponentialMovingAverage(decay=config['training']['ema_decay'])
        callbacks.append(ema)

    trainer = pl.Trainer(logger=wandb_logger, **trainer_config, callbacks=callbacks)
    
    # train
    trainer.fit(model, datamodule=data_module, ckpt_path=ckpt_file)
