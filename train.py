import argparse
from pathlib import Path
import yaml
import dgl
from torch.utils.data import DataLoader
import pytorch_lightning as pl
from pytorch_lightning.callbacks import LearningRateMonitor, TQDMProgressBar
from pytorch_lightning import seed_everything
from pytorch_lightning.loggers import WandbLogger
from pytorch_lightning.callbacks.progress.tqdm_progress import Tqdm
from pytorch_lightning.utilities import rank_zero_only
import wandb
import dgl
import sys
import os
import pandas as pd
import logging
from tqdm import tqdm

# Match pose_estimation_experiment: avoid wandb 0.16.x METADATA crash
os.environ.setdefault('WANDB__SAVE_REQUIREMENTS', 'false')
# torch.load defaults to weights_only=False once flowmol is imported (tasknet/flowmol/__init__.py).

# from models.ligand_edm import LigandEquivariantDiffusion
from flowmol.models.flowmol import FlowMol
from flowmol.data_processing.data_module import MoleculeDataModule
from flowmol.model_utils.sweep_config import merge_config_and_args, register_hyperparameter_args
from flowmol.model_utils.load import read_config_file, model_from_config, data_module_from_config, apply_overrides, tasknet_name, config_pieces
from flowmol.utils.ema import ExponentialMovingAverage

# float32 matmul stays at full precision ("highest"); drop Lightning's suggestion to lower it.
logging.getLogger('lightning_utilities.core.rank_zero').addFilter(
    lambda record: 'set_float32_matmul_precision' not in record.getMessage())

class TrainOnlyProgressBar(TQDMProgressBar):
    """One bar only: the nested validation bar leaves cursor-up codes ([A) in Slurm logs."""

    def init_validation_tqdm(self):
        return Tqdm(disable=True)

    # Validation output (sampling metrics, the per-epoch summary) goes after the finished train bar:
    # end the bar's line when validation starts and keep it from redrawing until training resumes.
    def on_validation_start(self, trainer, pl_module):
        super().on_validation_start(trainer, pl_module)
        bar = self._train_progress_bar
        if trainer.sanity_checking or not self.is_enabled or bar is None or bar.disable:
            return
        bar.refresh()
        bar.fp.write('\n')
        bar.fp.flush()
        bar.disable = True

    def _resume_train_bar(self):
        if self.is_enabled and self._train_progress_bar is not None:
            self._train_progress_bar.disable = False

    def on_train_epoch_start(self, trainer, *args):
        self._resume_train_bar()
        super().on_train_epoch_start(trainer, *args)

    def on_train_batch_start(self, trainer, pl_module, batch, batch_idx):
        # validation in the middle of an epoch (val_check_interval < 1)
        self._resume_train_bar()

    def get_metrics(self, trainer, pl_module):
        metrics = super().get_metrics(trainer, pl_module)
        metrics.pop('v_num', None)
        return metrics


class ValMetricsCSV(pl.Callback):
    """After each validation: one row in val_metrics.csv (val losses + sampled-molecule metrics)
    and one summary line in the log. ``is_best`` is True when that validation set a new best
    (so best.ckpt was written then); it is decided once and not changed later.
    On --resume the existing file is kept and new rows are appended."""

    def __init__(self, path: Path):
        self.path = path
        self.rows = []
        self.best_value = None
        if self.path.exists():
            self.rows = pd.read_csv(self.path).to_dict('records')

    def _is_better(self, value, ckpt) -> bool:
        return self.best_value is None or (value < self.best_value if ckpt.mode == 'min' else value > self.best_value)

    def on_train_start(self, trainer, pl_module):
        # The checkpoint is restored by now. Rows logged after it (the job was killed before the next
        # save) are run again from here, so drop them; then rebuild the best value from what is left.
        if not trainer.is_global_zero or not self.rows:
            return
        # Rows without a step (files written before the column existed) are kept.
        self.rows = [r for r in self.rows if not (pd.notna(r.get('step')) and r['step'] > trainer.global_step)]
        ckpt = trainer.checkpoint_callback
        for r in self.rows:
            value = r.get(ckpt.monitor) if ckpt is not None else None
            if pd.notna(value) and self._is_better(value, ckpt):
                self.best_value = value

    def on_validation_end(self, trainer, pl_module):
        # Epoch-level values are final only here, after on_validation_epoch_end.
        if trainer.sanity_checking or not trainer.is_global_zero:
            return
        sample_keys = set(getattr(pl_module, 'sample_metric_keys', []))
        row = {'epoch': trainer.current_epoch, 'step': trainer.global_step}
        for k, v in trainer.callback_metrics.items():
            if k.endswith(('_step', '_epoch')):
                continue
            if k.startswith('val_') or k.endswith('_val_loss') or k in sample_keys:
                row[k] = float(v)
        # ModelCheckpoint runs after this callback, so apply its rule here: same monitor and mode,
        # strict improvement, first value counts.
        ckpt = trainer.checkpoint_callback
        value = row.get(ckpt.monitor) if ckpt is not None else None
        improved = value is not None and self._is_better(value, ckpt)
        if improved:
            self.best_value = value
        row = {'epoch': row['epoch'], 'step': row['step'], 'is_best': improved,
               **{k: v for k, v in row.items() if k not in ('epoch', 'step')}}
        self.rows.append(row)
        pd.DataFrame(self.rows).to_csv(self.path, index=False)

        summary = [f"val_fm={row['val_total_loss']:.4f}"] if 'val_total_loss' in row else []
        for k in ('frac_valid_mols', 'pb_valid'):
            if k in row:
                summary.append(f'{k}={row[k]:.3f}')
        tqdm.write(f"[epoch {row['epoch']}] " + ' '.join(summary))


class ConfProbeCSV(pl.Callback):
    """Head-confidence (Hedge) probes: one row per probe in conf_probe.csv, and after every
    train epoch plots/hedge.png (x = epoch; per head: probe ranking accuracy c, task-net energy
    weight, loss-net loss weight). On --resume rows past the restored step are dropped."""

    def __init__(self, run_dir: Path):
        self.path = run_dir / 'conf_probe.csv'
        self.plot_path = run_dir / 'plots' / 'hedge.png'
        self.rows = pd.read_csv(self.path).to_dict('records') if self.path.exists() else []

    def on_train_start(self, trainer, pl_module):
        self.rows = [r for r in self.rows if r['step'] <= trainer.global_step]

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        row = pl_module.last_conf_probe
        if row is None:
            return
        pl_module.last_conf_probe = None
        self.rows.append(row)
        pd.DataFrame(self.rows).to_csv(self.path, index=False)

    def on_train_epoch_end(self, trainer, pl_module):
        if not self.rows:
            return
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        df = pd.DataFrame(self.rows)
        heads = [k[len('conf_c_'):] for k in df.columns if k.startswith('conf_c_')]
        x = df['conf_probe_epoch']
        panels = [('conf_c_', 'probe ranking accuracy $c_k$', 0.5),
                  ('conf_pose_w_', 'task-net energy weight', 1.0 / len(heads)),
                  ('conf_loss_w_', 'loss-net loss weight', 1.0 / len(heads))]
        fig, axes = plt.subplots(len(panels), 1, figsize=(6, 7), sharex=True)
        for ax, (prefix, label, ref) in zip(axes, panels):
            for head in heads:
                ax.plot(x, df[prefix + head], marker='.', label=head)
            ax.axhline(ref, color='gray', linestyle='--', linewidth=0.8)
            ax.set_ylabel(label)
            ax.grid(alpha=0.3)
        axes[0].legend(loc='lower right')
        axes[-1].set_xlabel('epoch')
        self.plot_path.parent.mkdir(exist_ok=True)
        fig.tight_layout()
        fig.savefig(self.plot_path, dpi=150)
        plt.close(fig)


def parse_args():
    p = argparse.ArgumentParser(description='Training Script')
    p.add_argument('--config', type=Path, default=None)
    p.add_argument('--resume', type=Path, default=None, help='Path to run directory or checkpoint file to resume from')
    p.add_argument('--seed-model', type=Path, default=None, help='Path to a model checkpoint to seed the model with')
    p.add_argument('--from-ckpt', type=Path, default=None,
                   help='Start a new run (new outputs/{jobid}, new wandb run) from --config, continuing the epoch, step '
                        'and optimizer state of this checkpoint, e.g. a run trained outside this repo')

    # create a boolean argument for whether or not this is a debug run
    p.add_argument('--debug', action='store_true')

    p.add_argument('--seed', type=int, default=None)
    p.add_argument('--set', nargs='*', action='extend', default=[], metavar='KEY=VALUE',
                   help='override any config value, e.g. --set mol_fm.seal_config.conf_hedge_eta=30 training.trainer_args.max_epochs=50')

    # create command line arguments for model hyperparameters
    register_hyperparameter_args(p)

    args = p.parse_args()

    if args.config is not None and args.resume is not None:
        raise ValueError('only specify a config file or a resume file but not both')
    if args.from_ckpt is not None and (args.config is None or args.resume is not None):
        raise ValueError('--from-ckpt needs --config and cannot be combined with --resume')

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
        ckpt_file = str(args.from_ckpt) if args.from_ckpt is not None else None


    # set seed
    if args.seed is not None:
        pl.seed_everything(args.seed)
    
    # process config file into dictionary
    config = read_config_file(config_file)

    # merge the config file with the command line arguments
    config = merge_config_and_args(config, args)
    config = apply_overrides(config, args.set)

    # Fake atoms and geometry distortion are FlowMol-only; other task-nets must not see them.
    if tasknet_name(config) != 'flowmol':
        for key in ('fake_atom_p', 'distort_p'):
            if config['mol_fm'].get(key, 0.0):
                print(f"tasknet={tasknet_name(config)}: ignoring mol_fm.{key}={config['mol_fm'][key]} (FlowMol only)")
            config['mol_fm'][key] = 0.0
    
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
        run_id = wandb.sdk.lib.runid.generate_id()  # wandb.util.generate_id was removed in newer wandb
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
    # Lightning 2.1 always passes anonymous=None; wandb >= 0.19 warns about it and ignores it.
    wandb_logger._wandb_init.pop('anonymous', None)
    # wandb_logger.experiment # not sure why this line is here...

    # save the config file to the run directory
    # include the run_id so we can resume this run later
    if args.resume is None and rank_zero_only.rank == 0:
        wandb_logger.experiment
        run_id = wandb_logger.experiment.id
        config['resume'] = {}
        config['resume']['run_id'] = run_id
        config['wandb']['name'] = wandb_logger.experiment.name
        # Under Slurm, one folder per job: outputs/{jobid}/
        run_dir = output_dir / os.environ.get('SLURM_JOB_ID', f'{wandb_logger.experiment.name}_{run_id}')
        run_dir.mkdir(parents=True, exist_ok=True)
        print('Results are being written to: ', run_dir)
        with open(run_dir / 'config.yaml', 'w') as f:
            # First line: what this run is (experiment file + command-line overrides).
            source = args.config if args.config is not None else args.resume
            f.write(f"# tasknet={tasknet_name(config)} | experiment={source} | overrides={' '.join(args.set) or 'none'}\n")
            yaml.dump(config, f)
        # The pieces it was built from, one file each: configs/{experiment,data,tasknet,lossnet}.yaml
        if args.config is not None:
            (run_dir / 'configs').mkdir(exist_ok=True)
            for name, piece in config_pieces(args.config).items():
                with open(run_dir / 'configs' / f'{name}.yaml', 'w') as f:
                    yaml.dump(piece, f, sort_keys=False)

    # create ModelCheckpoint callback
    if rank_zero_only.rank == 0:
        checkpoints_dir = run_dir / 'checkpoints'
    else:
        checkpoints_dir = Path('/scr') / 'checkpoints'
    checkpoint_config = dict(config['checkpointing'])
    checkpoint_config['dirpath'] = str(checkpoints_dir)
    save_last = checkpoint_config.pop('save_last', False)
    # Two callbacks: with one, Lightning 2.1 makes last.ckpt a link to the latest top-k file,
    # so last.ckpt (and --resume) silently falls back to the best epoch. The best callback
    # comes first: trainer.checkpoint_callback (used by ValMetricsCSV) returns the first one.
    checkpoint_callbacks = [pl.callbacks.ModelCheckpoint(**checkpoint_config, save_last=False)]
    if save_last:
        # save_top_k=0: only last.ckpt, always a real file holding the latest weights.
        checkpoint_callbacks.append(pl.callbacks.ModelCheckpoint(
            dirpath=checkpoint_config['dirpath'], save_top_k=0, save_last=True,
            every_n_epochs=checkpoint_config.get('every_n_epochs'),
            enable_version_counter=False))

    # create data module
    data_module: MoleculeDataModule = data_module_from_config(config)

    # create model
    model: FlowMol = model_from_config(config, seed_ckpt=args.seed_model)

    # get pl trainer config
    trainer_config = config['training']['trainer_args']

    # compute the validation interval and add arguments for the pl.Trainer object accordingly
    trainer_config['val_check_interval'] = config['training']['evaluation']['val_loss_interval']
    trainer_config['check_val_every_n_epoch'] = 1

    # if this is a debug run, set limit_train_batches to 10
    if args.debug:
        trainer_config['limit_train_batches'] = 100

    trainer_config['use_distributed_sampler'] = True
        
    # set refresh rate for progress bar via TQDMProgressBar callback
    if args.debug:
        refresh_rate = 1
    else:
        refresh_rate = 20
    pbar_callback = TrainOnlyProgressBar(refresh_rate=refresh_rate)

    callbacks = [*checkpoint_callbacks, pbar_callback]
    if 'ema_decay' in config['training'] and config['training']['ema_decay'] > 0:
        ema = ExponentialMovingAverage(decay=config['training']['ema_decay'])
        callbacks.append(ema)

    # outputs/{jobid}/val_metrics.csv: one row per epoch (val losses + sampled-molecule metrics)
    if rank_zero_only.rank == 0:
        callbacks.append(ValMetricsCSV(run_dir / 'val_metrics.csv'))
        # outputs/{jobid}/conf_probe.csv + plots/hedge.png: only for runs with head-confidence weighting
        if getattr(model, 'head_conf', None) is not None and model.head_conf.cfg.enabled:
            callbacks.append(ConfProbeCSV(run_dir))

    trainer = pl.Trainer(logger=wandb_logger, **trainer_config, callbacks=callbacks)
    
    # train
    trainer.fit(model, datamodule=data_module, ckpt_path=ckpt_file)
