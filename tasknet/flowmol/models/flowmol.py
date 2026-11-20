from typing import Dict, List, Optional, Tuple
import os
import torch
import torch.distributed as dist
import torch.optim as optim
import torch.nn as nn
import pytorch_lightning as pl
import dgl
import torch.nn.functional as fn
from torch.distributions import Exponential
from pathlib import Path

from flowmol.models.lr_scheduler import LRScheduler
from flowmol.models.interpolant_scheduler import InterpolantScheduler
from flowmol.models.vector_field import EndpointVectorField, VectorField, DirichletVectorField
from flowmol.models.ctmc_vector_field import CTMCVectorField
from lossnet.lossnet import build_loss_net, evaluate_pose_batch
from lossnet.features import fake_atom_mask
from lossnet.loss import (
    MarginRMSELoss,
    MultiheadMarginLoss,
    gold_anchor_loss,
    multihead_gold_anchor_loss,
    multihead_pose_energy,
    regression_negatives_loss,
)
from lossnet.negative.sampling import MarginNegativeConfig, sample_margin_negatives
from lossnet.margin.delta_compose import build_delta_composer, compute_delta_terms
from lossnet.margin.geom_metrics import build_geometry_index
from lossnet.margin.multihead import DEFAULT_HEAD_ORDER, multihead_raw_margins
from lossnet.head_confidence import (
    ConfidenceConfig,
    HeadConfidence,
    ranking_accuracy,
)

from flowmol.data_processing.utils import build_edge_idxs, get_upper_edge_mask, get_batch_idxs
from flowmol.data_processing.priors import uniform_simplex_prior, biased_simplex_prior, batched_rigid_alignment, rigid_alignment
from flowmol.data_processing.priors import inference_prior_register, edge_prior
from flowmol.analysis.molecule_builder import SampledMolecule
from flowmol.analysis.metrics import SampleAnalyzer
from einops import rearrange


def _dist_sum_(*tensors: torch.Tensor) -> None:
    """In-place sum across DDP ranks. No-op for a single process.

    Every rank that enters the hedge probe must call this. The EMA probe does not.
    """
    if not dist.is_available() or not dist.is_initialized():
        return
    if dist.get_world_size() < 2:
        return
    for tensor in tensors:
        dist.all_reduce(tensor, op=dist.ReduceOp.SUM)


class FlowMol(pl.LightningModule):

    canonical_feat_order = ['x', 'a', 'c', 'e']
    node_feats = ['x', 'a', 'c']
    edge_feats = ['e']

    def __init__(self,
                 atom_type_map: List[str],               
                 n_atoms_hist_file: str,
                 marginal_dists_file: str,                 
                 n_atom_charges: int = 6,
                 sample_interval: float = 1.0, # how often to sample molecules from the model, measured in epochs
                 n_mols_to_sample: int = 64, # how many molecules to sample from the model during each sample/eval step during training
                 time_scaled_loss: bool = True,
                 exclude_charges: bool = False,
                 weight_ae: bool = False, # whether or not to apply weights to the atom and edge losses (infrequent categories given more weight)
                 target_blur: float = 0.0, # how much to blur the target distribution for categorical features
                 parameterization: str = 'endpoint', # how to parameterize the flow-matching objective, can be 'endpoint', 'vector-field', or 'dirichlet'
                 total_loss_weights: Dict[str, float] = {}, 
                 lr_scheduler_config: dict = {},
                 interpolant_scheduler_config: dict = {},
                 vector_field_config: dict = {},
                 prior_config: dict = {},
                 default_n_timesteps: int = 250,
                 ema_weight: float = 0.999, # TODO: currently unused but thought i implemented it at some point? maybe floating in a branch somewhere
                 fake_atom_p: float = 0.0,
                 fake_atom_std: float = 1.0,
                 distort_p: float = 0.0,
                 distort_t: float = 0.5,
                 explicit_aromaticity: bool = False,
                 cond_feats: Optional[List[str]] = None, # features given instead of generated, e.g. [a, c, e]: 2D graph -> 3D structure
                 seal_config: Optional[dict] = None,
                 tasknet: str = 'flowmol', # flowmol | megalodon: the generator; data, loss-net and evaluation stay the same
                 megalodon_config: Optional[dict] = None,
                 ):
        super().__init__()

        self.tasknet = str(tasknet).lower()
        if self.tasknet not in ('flowmol', 'megalodon'):
            raise ValueError(f'tasknet must be flowmol or megalodon, got {tasknet!r}')
        if self.tasknet != 'flowmol':
            # Fake atoms and geometry distortion are FlowMol-only: whatever the config says, they are off.
            fake_atom_p = 0.0
            distort_p = 0.0

        self.lr_scheduler_config = lr_scheduler_config
        self.atom_type_map = atom_type_map
        self.n_atom_types = len(atom_type_map)
        self.n_atom_charges = n_atom_charges
        self.n_bond_types = 5 if explicit_aromaticity else 4
        self.total_loss_weights = total_loss_weights
        self.time_scaled_loss = time_scaled_loss
        self.prior_config = prior_config
        self.exclude_charges = exclude_charges
        self.marginal_dists_file = marginal_dists_file
        self.parameterization = parameterization
        self.weight_ae = weight_ae
        self.target_blur = target_blur
        self.n_atoms_hist_file = n_atoms_hist_file
        self.default_n_timesteps = default_n_timesteps
        self.distort_p = distort_p
        self.distort_t = distort_t
        self.explicit_aromaticity = explicit_aromaticity

        # Conditional generation: these features are held at their ground-truth value instead of being
        # generated, so they are neither noised nor trained on. cond_feats=[a, c, e] is conformer
        # generation (the 2D graph is given, only coordinates are sampled).
        self.cond_feats = tuple(cond_feats or ())
        if self.cond_feats:
            unknown = [f for f in self.cond_feats if f not in self.canonical_feat_order]
            if unknown:
                raise ValueError(f'cond_feats must be among {self.canonical_feat_order}, got {unknown}')
            if 'x' in self.cond_feats:
                raise ValueError('cond_feats cannot contain x: there would be nothing left to generate')
            if self.tasknet != 'flowmol':
                raise NotImplementedError(f'cond_feats is FlowMol-only, got tasknet={self.tasknet}')
            if self.parameterization != 'ctmc':
                raise NotImplementedError(
                    f'cond_feats needs parameterization=ctmc, got {self.parameterization}')
            if fake_atom_p > 0:
                # Training this way would ask the model to place fake atoms it was handed as "given".
                # Not fatal: loading an unconditional checkpoint (trained with fake atoms) for
                # zero-shot conditional sampling lands here, and the given molecules have no fake atoms.
                print(f'cond_feats={list(self.cond_feats)} with fake_atom_p={fake_atom_p}: '
                      'fine for sampling from an unconditional checkpoint, wrong for training '
                      '(use fake_atom_p=0, as configs/experiments/qm9/flowmol/conditional.yaml does)')
        self.gen_feats = tuple(f for f in self.canonical_feat_order if f not in self.cond_feats)

        # fake atoms settings
        self.fake_atom_p = fake_atom_p
        self.fake_atom_std = fake_atom_std
        self.fake_atoms = fake_atom_p > 0
        if self.fake_atoms:
            self.n_atom_types += 1

        if self.weight_ae and parameterization == 'vector-field':
            raise NotImplementedError('weighting the atom and edge losses is not yet implemented for the vector-field parameterization')
        
        if self.target_blur != 0.0 and parameterization == 'vector-field':
            raise NotImplementedError('blurring the target distribution is not yet implemented for the vector-field parameterization')
        
        if self.target_blur < 0.0:
            raise ValueError('target_blur must be non-negative')
        
        # if provided filepath to data dir does not exist, assume it is relative to the repo root
        processed_data_dir = Path(self.marginal_dists_file).parent
        if not processed_data_dir.exists():
            repo_root = Path(__file__).parent.parent.parent
            processed_data_dir = repo_root / processed_data_dir
            self.marginal_dists_file = processed_data_dir / self.marginal_dists_file.name
            self.n_atoms_hist_file = processed_data_dir / self.n_atoms_hist_file.name

            if not self.n_atoms_hist_file.exists():
                raise FileNotFoundError(f"Could not find n_atoms_hist_file at {self.n_atoms_hist_file}. Please provide a valid path.")

        # do some boring stuff regarding the prior distribution
        self.configure_prior()

        if self.exclude_charges:
            self.node_feats.remove('c')
            self.canonical_feat_order.remove('c')
            self.total_loss_weights.pop('c')

        # create a dictionary mapping feature -> number of categories
        self.n_cat_dict = {
            'a': self.n_atom_types,
            'c': n_atom_charges,
            'e': self.n_bond_types,
        }

        for feat in self.canonical_feat_order:
            if feat not in total_loss_weights:
                self.total_loss_weights[feat] = 1.0

                # print warning if the user has not specified a loss weight for a feature
                print(f'WARNING: no loss weight specified for feature {feat}, using default of 1.0')

        self.exp_dist = Exponential(1.0)
        
        # construct histogram of number of atoms in each ligand
        self.build_n_atoms_dist(n_atoms_hist_file=self.n_atoms_hist_file)

        # create interpolant scheduler and vector field
        # FlowMol's schedule; other task-nets bring their own interpolants.
        self.interpolant_scheduler = None
        if self.tasknet == 'flowmol':
            self.interpolant_scheduler = InterpolantScheduler(canonical_feat_order=self.canonical_feat_order,
                                                              **interpolant_scheduler_config)
        
        # check that a valid parameterization was specified
        if self.parameterization not in ['endpoint', 'vector-field', 'dirichlet', 'ctmc']:
            raise ValueError(f'parameterization must be one of "endpoint", "vector-field", or "dirichlet", "ctmc", got {self.parameterization}')

        if self.parameterization == 'endpoint':
            vector_field_class = EndpointVectorField
        elif self.parameterization == 'vector-field':
            vector_field_class = VectorField
        elif self.parameterization == 'dirichlet':
            vector_field_class = DirichletVectorField
        elif self.parameterization == 'ctmc':
            vector_field_class = CTMCVectorField

        if self.tasknet == 'megalodon':
            # Imported here so FlowMol runs do not need Megalodon's dependencies.
            from flowmol.models.megalodon_tasknet import MegalodonTaskNet
            if megalodon_config is None:
                raise ValueError('tasknet=megalodon needs a top-level `megalodon:` config section')
            self.vector_field = MegalodonTaskNet(megalodon_config,
                                                 n_atom_types=self.n_atom_types,
                                                 n_charges=n_atom_charges,
                                                 n_bond_types=self.n_bond_types,
                                                 marginal_dists_file=self.marginal_dists_file)
        else:
            if self.cond_feats:
                vector_field_config = {**vector_field_config, 'cond_feats': self.cond_feats}
            self.vector_field = vector_field_class(n_atom_types=self.n_atom_types,
                                               canonical_feat_order=self.canonical_feat_order,
                                               interpolant_scheduler=self.interpolant_scheduler, 
                                               n_charges=n_atom_charges, 
                                               n_bond_types=self.n_bond_types,
                                               exclude_charges=self.exclude_charges,
                                               fake_atoms=self.fake_atoms,
                                               **vector_field_config)
        # Grad-norm clip on the task-net optimizer only (manual optimization cannot use Trainer clipping).
        self.task_grad_clip = getattr(self.vector_field, 'gradient_clip_value', None)

        # SEAL energy loss-net (optional)
        self.seal_config = dict(seal_config or {})
        self.seal_type = self.seal_config.get('type', 'baseline')
        self.seal_enabled = self.seal_type in ('dynamic', 'static')
        self.loss_net = None
        self.margin_loss_fn = None
        if self.seal_enabled:
            loss_net_cfg = dict(self.seal_config)
            loss_net_cfg['n_atom_types'] = self.n_atom_types
            loss_net_cfg['n_charges'] = n_atom_charges
            loss_net_cfg['n_bond_types'] = self.n_bond_types
            loss_net_cfg['fake_atoms'] = self.fake_atoms
            loss_net_cfg['explicit_aromaticity'] = self.explicit_aromaticity

            # Multihead: one energy per geometry term (rmse/bond/dihedral).
            self.seal_multihead = str(
                self.seal_config.get('loss_head_mode', 'scalar')
            ).lower() == 'multihead'
            head_order = self.seal_config.get('multihead_head_order', DEFAULT_HEAD_ORDER)
            if isinstance(head_order, str):
                head_order = tuple(t.strip() for t in head_order.split(',') if t.strip())
            self.seal_head_order = tuple(head_order)
            if self.seal_multihead:
                loss_net_cfg['n_energy_heads'] = len(self.seal_head_order)
                loss_net_cfg['head_order'] = self.seal_head_order

            self.loss_net = build_loss_net(loss_net_cfg)
            if self.seal_multihead and len(self.seal_head_order) == 1:
                # Loss nets squeeze a single head to (B,) for the scalar path; multihead code expects (B, 1).
                self.loss_net.register_forward_hook(lambda _m, _inp, out: out.unsqueeze(-1))
            self.margin_loss_fn = MarginRMSELoss(
                margin_ratio=self.seal_config.get('margin_ratio', 1.0),
                delta_mode=self.seal_config.get('margin_delta_mode', 'rmse'),
                margin_alpha=float(self.seal_config.get('margin_alpha', 1.0)),
                train_mode=self.seal_config.get('train_mode', 'margin'),
                base_mode=self.seal_config.get('margin_base_mode', 'hinge'),
                cali_beta=float(self.seal_config.get('margin_cali_beta', 1.0)),
                ff_beta=float(self.seal_config.get('ff_beta', 0.0)),
                ff_warmup_epochs=float(self.seal_config.get('ff_warmup_epochs', 1.0)),
                ff_fail_rate_disable=float(self.seal_config.get('ff_fail_rate_disable', 0.5)),
                ff_fail_min_samples=int(self.seal_config.get('ff_fail_min_samples', 64)),
                atom_type_map=self.atom_type_map,
                fake_atoms=self.fake_atoms,
                explicit_aromaticity=self.explicit_aromaticity,
            )
            self.seal_train_mode = self.margin_loss_fn.train_mode
            self.seal_input_mode = self.seal_config.get('input_mode', 'coords_plus_gt_ace')
            self.seal_topology = self.seal_config.get('topology', 'complete')
            self.seal_energy_weight = float(self.seal_config.get('energy_weight', 1e-3))
            self.seal_lr_loss = float(self.seal_config.get('lr_loss', 1e-4))
            self.seal_anneal = bool(self.seal_config.get('anneal', False))
            self.loss_eval_during_dynamic = bool(
                self.seal_config.get('loss_eval_during_dynamic', True)
            )
            self.margin_neg_cfg = MarginNegativeConfig.from_seal_dict(self.seal_config)
            self._margin_neg_logged = False

            # Geometry: composed scalar delta and/or multihead heads.
            self.seal_clash_scale = float(self.seal_config.get('clash_scale', 0.8))
            self.seal_dihedral_sin_threshold = float(
                self.seal_config.get('dihedral_sin_threshold', 0.1)
            )
            self.delta_composer = build_delta_composer(self.seal_config)
            self._geom_index_cache = {}

            geom_terms_needed = set()
            if self.delta_composer is not None:
                geom_terms_needed.update(t for t in self.delta_composer.terms if t != 'rmse')
            if self.seal_multihead:
                geom_terms_needed.update(t for t in self.seal_head_order if t != 'rmse')
            self.seal_needs_geom = len(geom_terms_needed) > 0
            self.seal_needs_clash = 'clash' in geom_terms_needed

            # Multihead loss + head weights + confidence.
            self.multihead_loss_fn = None
            self.head_conf = None
            if self.seal_multihead:
                h = len(self.seal_head_order)
                self.multihead_margin_scales = [
                    float(s) for s in self.seal_config.get(
                        'multihead_margin_scales', [1.0] * h)
                ]
                self.multihead_loss_prior = [
                    float(w) for w in self.seal_config.get(
                        'multihead_head_loss_weights', [1.0] * h)
                ]
                self.multihead_pose_prior = [
                    float(w) for w in self.seal_config.get(
                        'multihead_pose_head_weights', [1.0] * h)
                ]
                self.multihead_loss_fn = MultiheadMarginLoss(
                    head_order=self.seal_head_order,
                    margin_scales=self.multihead_margin_scales,
                    head_loss_weights=self.multihead_loss_prior,
                    margin_ratio=float(self.seal_config.get('margin_ratio', 1.0)),
                    train_mode=self.seal_train_mode,
                    base_mode=self.seal_config.get('margin_base_mode', 'hinge'),
                    cali_beta=float(self.seal_config.get('margin_cali_beta', 1.0)),
                    gt_energy_anchor_weight=float(
                        self.seal_config.get('multihead_gt_anchor_weight', 0.0)),
                    dihedral_sin_threshold=self.seal_dihedral_sin_threshold,
                    scale_mode=self.seal_config.get('multihead_scale_mode', 'running_mean'),
                    scale_momentum=float(
                        self.seal_config.get('multihead_scale_momentum', 0.99)),
                )
                self._pose_head_weights = list(self.multihead_pose_prior)
                conf_cfg = ConfidenceConfig.from_seal_dict(self.seal_config)
                self.head_conf = HeadConfidence(
                    conf_cfg, n_heads=h, head_order=self.seal_head_order,
                )
                if conf_cfg.weighting == "hedge" and os.environ.get(
                    "SLURM_PROCID", os.environ.get("RANK", "0")
                ) == "0":
                    print(
                        "Head confidence weighting=hedge "
                        f"eta={conf_cfg.hedge_eta} gamma={conf_cfg.hedge_gamma} mode={conf_cfg.mode}; "
                        "sum-1 lambda (pose softmax(s), loss softmax(-s)). "
                        f"The first {conf_cfg.warmup_epochs} epoch(s) are not "
                        "accumulated. DDP sums probe counts before the update."
                    )
            self.seal_neg_margin_ratio = float(
                self.seal_config.get('margin_neg_margin_ratio',
                                     self.seal_config.get('margin_ratio', 1.0))
            )

            if self.seal_type == 'dynamic':
                self.automatic_optimization = False
            elif self.seal_type == 'static':
                for param in self.loss_net.parameters():
                    param.requires_grad = False

        self.sample_interval = sample_interval # how often to sample molecules from the model, measured in epochs
        self.n_mols_to_sample = n_mols_to_sample # how many molecules to sample from the model during each sample/eval step during training
        self.last_probe_marker = 0.0
        self._weight_probe_loader = None
        self.last_conf_probe = None  # latest probe row; train.py's ConfProbeCSV takes it
        # Training-time sampling skips the Megalodon *_w1 metrics: every DDP rank would load the
        # reference file (1.6 GB on disk for GEOM, several times that in memory). The final eval computes them.
        self.sample_analyzer = SampleAnalyzer(processed_data_dir=processed_data_dir, megalodon_geometry=False)


        # record the last epoch value for training steps -  this is really hacky but it lets me
        # align the validation losses with the correspoding training epoch value on W&B
        self.last_epoch_exact = 0

        self.save_hyperparameters()

    def configure_prior(self):
        # load the marginal distributions of atom types, bond orders and the conditional distribution of charges given atom type
        # p_a, p_c, p_e, p_c_given_a = torch.load(self.marginal_dists_file)
        # self.p_a = p_a
        # self.p_e = p_e

        # add the marginal distributions as arguments to the prior sampling functions
        # if self.prior_config['a']['type'] == 'marginal':
        #     self.prior_config['a']['kwargs']['p'] = p_a

        # if self.prior_config['e']['type'] == 'marginal':
        #     self.prior_config['e']['kwargs']['p'] = p_e

        # if self.prior_config['c']['type'] == 'marginal':
        #     self.prior_config['c']['kwargs']['p'] = p_c
        
        # if self.prior_config['c']['type'] == 'c-given-a':
        #     self.prior_config['c']['kwargs']['p_c_given_a'] = p_c_given_a

        for modality in ['a', 'c', 'e']:
            prior_type = self.prior_config[modality]['type']
            if prior_type != 'ctmc':
                raise NotImplementedError('Only ctmc masked priors are supported for categorical features. All other options depracated.')
                
    def configure_loss_fns(self, device):    
        # instantiate loss functions
        if self.time_scaled_loss:
            reduction = 'none'
        else:
            reduction = 'mean'

        if self.parameterization in  ['endpoint', 'dirichlet', 'ctmc']:
            categorical_loss_fn = nn.CrossEntropyLoss
        elif self.parameterization == 'vector-field':
            categorical_loss_fn = nn.MSELoss


        if self.weight_ae:
            a_kwargs = {'weight': (1 - self.p_a).to(device)}
            e_kwargs = {'weight': (1 - self.p_e).to(device)}
        else:
            a_kwargs = {}
            e_kwargs = {}

        if self.parameterization == 'ctmc':
            cat_kwargs = {'ignore_index': -100}
        else:
            cat_kwargs = {}

        self.loss_fn_dict = {
            'x': nn.MSELoss(reduction=reduction),
            'a': categorical_loss_fn(reduction=reduction, **a_kwargs, **cat_kwargs),
            'c': categorical_loss_fn(reduction=reduction, **cat_kwargs),
            'e': categorical_loss_fn(reduction=reduction, **e_kwargs, **cat_kwargs),
        }

    def on_train_start(self):
        if self.seal_type == 'static' and self.loss_net is not None:
            self.loss_net.eval()
        conf = getattr(self, "head_conf", None)
        if conf is not None and conf.cfg.enabled:
            self._weight_probe_loader = self.trainer.datamodule.weight_probe_dataloader()
            if int(self.global_rank) == 0:
                print(
                    "Dedicated weight probe: "
                    f"interval={conf.cfg.probe_interval} "
                    f"max_batches/rank={conf.cfg.probe_max_batches} "
                    f"warmup={conf.cfg.warmup_epochs} "
                    f"weighting={conf.cfg.weighting}. "
                    "Does not use limit_val_batches or val_total_loss."
                )

    def on_validation_epoch_start(self):
        # One cycle per epoch: train -> sample n_mols_to_sample molecules -> validation loss.
        # n_mols_to_sample is the total across ranks (e.g. 100 -> 25 on each of 4 GPUs).
        if self.trainer.sanity_checking or self.sample_interval <= 0:
            return
        world_size = max(int(self.trainer.world_size), 1)
        rank = int(self.trainer.global_rank)
        base, rem = divmod(int(self.n_mols_to_sample), world_size)
        n_local = base + (1 if rank < rem else 0)
        if n_local == 0:
            raise RuntimeError(
                f'n_mols_to_sample={self.n_mols_to_sample} is smaller than world_size={world_size}'
            )
        with torch.no_grad():
            if self.cond_feats:
                # Conditional runs generate for given molecules, so take them from the validation set.
                sampled_molecules = self.sample(
                    cond_graph=self._validation_cond_graph(n_local), device=self.device)
            else:
                sampled_molecules = self.sample_random_sizes(n_molecules=n_local, device=self.device)
        sampled_mols_metrics = self.sample_analyzer.analyze(
            sampled_molecules,
            energy_div=False,
            functional_validity=True,
            posebusters=True,
        )
        sampled_mols_metrics = {
            key: float(value) for key, value in sampled_mols_metrics.items()
        }
        # Counts match across ranks, so the cross-rank mean is the mean over all molecules.
        self.log_dict(sampled_mols_metrics, sync_dist=world_size > 1)
        self.sample_metric_keys = list(sampled_mols_metrics)  # read by train.py's val_metrics.csv writer

    def _validation_cond_graph(self, n_molecules: int) -> dgl.DGLGraph:
        """Conditional runs: the first n_molecules of the validation set, as one batched graph."""
        loader = self.trainer.val_dataloaders
        if isinstance(loader, (list, tuple)):
            loader = loader[0]
        mols = []
        for batch in loader:
            mols.extend(dgl.unbatch(batch.to(self.device)))
            if len(mols) >= n_molecules:
                break
        if len(mols) < n_molecules:
            raise RuntimeError(
                f'validation set has {len(mols)} molecules, need {n_molecules} to sample'
            )
        return dgl.batch(mols[:n_molecules])

    def on_train_batch_end(self, outputs, batch, batch_idx):
        if hasattr(self.vector_field, 'update_ema'):
            self.vector_field.update_ema()

    def on_before_optimizer_step(self, optimizer):
        if self.task_grad_clip and optimizer is getattr(self, '_task_optimizer', None):
            torch.nn.utils.clip_grad_norm_(self.vector_field.parameters(), self.task_grad_clip)

    def on_save_checkpoint(self, checkpoint):
        # Probe marker and weights live outside Lightning state. Store them so
        # resume does not reset lambda or re-step the same slot.
        super().on_save_checkpoint(checkpoint)
        conf = getattr(self, "head_conf", None)
        if conf is None:
            return
        if conf.cfg.enabled:
            checkpoint["head_confidence_probe"] = {
                "last_probe_marker": float(self.last_probe_marker),
            }
            checkpoint["head_confidence_state"] = conf.state_dict()
            # Older keys kept so already-running EMA / Hedge resumes still load.
            if conf.confidence is not None:
                checkpoint["head_confidence_ema"] = list(conf.confidence)
            if conf.hedge is not None:
                checkpoint["head_confidence_hedge"] = conf.hedge.state_dict()

    def on_load_checkpoint(self, checkpoint):
        super().on_load_checkpoint(checkpoint)
        conf = getattr(self, "head_conf", None)
        if conf is None:
            return
        probe_state = checkpoint.get("head_confidence_probe")
        if isinstance(probe_state, dict) and "last_probe_marker" in probe_state:
            self.last_probe_marker = float(probe_state["last_probe_marker"])
        loaded = False
        unified = checkpoint.get("head_confidence_state")
        if isinstance(unified, dict) and unified.get("name") == conf.cfg.weighting:
            conf.load_state_dict(unified)
            loaded = True
        elif conf.cfg.weighting == "ema":
            ema = checkpoint.get("head_confidence_ema")
            if ema is not None and len(ema) == conf.n_heads:
                conf.load_state_dict(
                    {"name": "ema", "algo": {"confidence": list(ema)}}
                )
                loaded = True
        elif conf.cfg.weighting == "hedge":
            blob = checkpoint.get("head_confidence_hedge")
            if isinstance(blob, dict):
                conf.load_state_dict({"name": "hedge", "algo": blob})
                loaded = True
            elif int(getattr(self, "global_rank", 0)) == 0:
                print(
                    "WARNING: checkpoint has no Hedge state; "
                    "starting from uniform lambda=1/K. EMA confidence is not copied."
                )
        # A checkpoint saved before the probe marker existed still carries EMA
        # confidence. Marker 0 is below warmup, so also accept the warmup boundary.
        will_apply = loaded and (
            conf.can_apply(self.last_probe_marker)
            or conf.can_apply(conf.cfg.warmup_epochs)
        )
        if will_apply:
            self._apply_conf_weights()
        if conf.hedge_eta_mismatch and os.environ.get(
            "SLURM_PROCID", os.environ.get("RANK", "0")
        ) == "0":
            print(
                "WARNING: checkpoint Hedge eta differs from conf_hedge_eta; "
                "restored log-weights, later updates use the current eta."
            )

    def _supervised_total(self, losses: Dict[str, torch.Tensor], device) -> torch.Tensor:
        total_loss = torch.zeros(1, device=device, requires_grad=False)
        for feat in self.gen_feats:
            total_loss = total_loss + self.total_loss_weights[feat] * losses[feat]
        return total_loss

    def _seal_energy_scale(self) -> float:
        scale = self.seal_energy_weight
        if self.seal_anneal and self.trainer is not None:
            max_epochs = max(int(self.trainer.max_epochs or 1), 1)
            scale = scale * float(self.current_epoch + 1) / float(max_epochs)
        return scale

    def _loss_net_kwargs(
        self,
        g: dgl.DGLGraph,
        positions: torch.Tensor,
        node_batch_idx: torch.Tensor,
    ) -> dict:
        kwargs = dict(
            positions=positions,
            node_batch_idx=node_batch_idx,
            batch_num_nodes=g.batch_num_nodes(),
            g=g,
            topology=self.seal_topology,
        )
        if self.seal_input_mode == 'coords_plus_gt_ace':
            kwargs['atom_types'] = g.ndata['a_1_true']
            kwargs['charges'] = g.ndata['c_1_true']
        return kwargs

    def _loss_net_on_poses(
        self,
        g: dgl.DGLGraph,
        poses: torch.Tensor,
        node_batch_idx: torch.Tensor,
    ) -> torch.Tensor:
        """Multihead-only: K poses in one forward. Returns (K, B, H)."""
        atom_types = None
        charges = None
        if self.seal_input_mode == 'coords_plus_gt_ace':
            atom_types = g.ndata['a_1_true']
            charges = g.ndata['c_1_true']
        return evaluate_pose_batch(
            self.loss_net,
            g,
            poses,
            node_batch_idx,
            topology=self.seal_topology,
            atom_types=atom_types,
            charges=charges,
        )

    def _clip_and_step(self, optimizer):
        if self.trainer is not None and self.trainer.gradient_clip_val:
            self.clip_gradients(
                optimizer,
                gradient_clip_val=self.trainer.gradient_clip_val,
                gradient_clip_algorithm=self.trainer.gradient_clip_algorithm or 'norm',
            )
        optimizer.step()
        optimizer.zero_grad()

    def _vf_predict_x(
        self,
        g: dgl.DGLGraph,
        eval_mode: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.tasknet == 'megalodon':
            if eval_mode:
                return self.vector_field.predict_x(g)
            _, out, node_batch_idx = self.vector_field.forward_train(g, epoch=self.current_epoch)
            return out['x'], node_batch_idx
        batch_size = g.batch_size
        device = g.device
        if not hasattr(self, 'loss_fn_dict'):
            self.configure_loss_fns(device=g.device)
        node_batch_idx, edge_batch_idx = get_batch_idxs(g)
        upper_edge_mask = get_upper_edge_mask(g)
        t = torch.rand(batch_size, device=device).float()
        g = self.vector_field.sample_conditional_path(
            g, t, node_batch_idx, edge_batch_idx, upper_edge_mask
        )
        if self.distort_p > 0.0:
            t_mask = (t > self.distort_t)[node_batch_idx]
            distort_mask = torch.rand(g.num_nodes(), 1, device=device) < self.distort_p
            distort_mask = distort_mask & t_mask.unsqueeze(-1)
            g.ndata['x_t'] = g.ndata['x_t'] + torch.randn_like(g.ndata['x_t']) * distort_mask * 0.5
        if eval_mode:
            self.vector_field.eval()
        with torch.set_grad_enabled(not eval_mode):
            vf_output = self.vector_field(
                g, t, node_batch_idx=node_batch_idx, upper_edge_mask=upper_edge_mask
            )
        if eval_mode:
            self.vector_field.train()
        return vf_output['x'], node_batch_idx

    def training_step(self, g: dgl.DGLGraph, batch_idx: int):

        # check if self has the attribute batches_per_epoch
        if not hasattr(self, 'batches_per_epoch'):
            self.batches_per_epoch = len(self.trainer.train_dataloader)

        # compute epoch as a float
        epoch_exact = self.current_epoch + batch_idx/self.batches_per_epoch
        self.last_epoch_exact = epoch_exact

        # update the learning rate
        self.lr_scheduler.step_lr(epoch_exact)

        if self._should_run_dedicated_probe(epoch_exact):
            self.last_probe_marker = epoch_exact
            self._run_dedicated_weight_probe(epoch_exact)

        # compute losses
        if self.seal_enabled and self.seal_type == 'dynamic':
            return self._seal_dynamic_training_step(g, batch_idx, epoch_exact)

        losses, vf_output, node_batch_idx = self._forward_pass(g)

        # create a dictionary of values to log
        train_log_dict = {}
        train_log_dict['epoch_exact'] = epoch_exact

        for key in losses:
            train_log_dict[f'{key}_train_loss'] = losses[key]

        total_loss = self._supervised_total(losses, g.device)
        if self.seal_enabled and self.seal_type == 'static':
            energy_scale = self._seal_energy_scale()
            x_hat = vf_output['x']
            energy_hat = self.loss_net(**self._loss_net_kwargs(g, x_hat, node_batch_idx))
            loss_energy = energy_hat.mean() * energy_scale
            total_loss = total_loss + loss_energy
            train_log_dict['train_sup_loss'] = self._supervised_total(losses, g.device)
            train_log_dict['train_energy_loss'] = loss_energy
            train_log_dict['train_e_diff'] = energy_hat.mean()

        self.log_dict(train_log_dict, sync_dist=True)
        self.log('train_total_loss', total_loss, on_step=True, sync_dist=True)
        bar = {'fm': self._supervised_total(losses, g.device)}
        if 'train_energy_loss' in train_log_dict:
            bar['e'] = train_log_dict['train_energy_loss']
        self.log_dict(bar, prog_bar=True, logger=False, on_step=True, on_epoch=False)

        return total_loss

    def _seal_geom_index(self, g, node_batch_idx, batch_num_nodes, pad_mask):
        """Build bond/angle/dihedral/clash index from GT topology for this batch."""
        if not getattr(self, 'seal_needs_geom', False):
            return None
        real_mask = None if pad_mask is None else ~pad_mask
        return build_geometry_index(
            g,
            node_batch_idx,
            batch_num_nodes,
            atom_type_map=self.atom_type_map,
            clash_scale=self.seal_clash_scale,
            real_mask=real_mask,
            need_clash=self.seal_needs_clash,
        )

    def _seal_composed_delta(
        self, positions, x_gt, node_batch_idx, batch_num_nodes, geom_index,
        update_stats=True, node_mask=None,
    ):
        """Composed scalar margin delta, or None when no composer is configured."""
        if self.delta_composer is None:
            return None
        terms = compute_delta_terms(
            positions,
            x_gt,
            node_batch_idx,
            batch_num_nodes,
            geom_index,
            terms=self.delta_composer.terms,
            dihedral_sin_threshold=self.seal_dihedral_sin_threshold,
            node_mask=node_mask,
        )
        return self.delta_composer(terms, update_stats=update_stats)

    def _seal_negative_loss(
        self,
        g: dgl.DGLGraph,
        x_ref: torch.Tensor,
        x_gt: torch.Tensor,
        energy_gt: torch.Tensor,
        node_batch_idx: torch.Tensor,
        geom_index=None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Extra loss-net term from gold-anchor negatives. Zero when modes are off."""
        cfg = self.margin_neg_cfg
        if self.seal_type != 'dynamic' or not cfg.active:
            return x_ref.new_zeros(()), {}

        if not self._margin_neg_logged:
            rank = 0
            if self.trainer is not None:
                rank = int(getattr(self.trainer, 'global_rank', 0) or 0)
            if rank == 0:
                print(cfg.summary())
            self._margin_neg_logged = True

        batch_num_nodes = g.batch_num_nodes()
        atom_types = g.ndata['a_1_true'] if self.fake_atoms else None
        pad_mask = fake_atom_mask(atom_types, self.fake_atoms)

        def energy_fn(positions: torch.Tensor) -> torch.Tensor:
            e = self.loss_net(**self._loss_net_kwargs(g, positions, node_batch_idx))
            # Langevin sampling needs a scalar energy; reduce heads by pose weights.
            if e.dim() == 2:
                return multihead_pose_energy(e, self._pose_head_weights)
            return e

        neg, _mode_ids = sample_margin_negatives(
            cfg,
            x_ref,
            x_gt,
            node_batch_idx,
            batch_num_nodes,
            fake_mask=pad_mask,
            energy_fn=energy_fn,
        )
        if neg.shape[0] == 0:
            return x_ref.new_zeros(()), {'neg_k': 0.0}

        def head_energy(positions):
            return self.loss_net(**self._loss_net_kwargs(g, positions, node_batch_idx))

        real_mask = None if pad_mask is None else ~pad_mask
        if self.seal_multihead:
            # (K, B, H) -> (B, K, H). Langevin sampling above stays one pose at a time.
            energy_neg = self._loss_net_on_poses(g, neg, node_batch_idx).transpose(0, 1)
            return multihead_gold_anchor_loss(
                energy_neg,
                energy_gt,
                neg,
                x_gt,
                node_batch_idx,
                batch_num_nodes,
                geom_index,
                head_order=self.seal_head_order,
                margin_scales=self.multihead_loss_fn.last_scales,
                head_loss_weights=self.multihead_loss_fn.head_loss_weights,
                margin_ratio=self.seal_neg_margin_ratio,
                train_mode=self.multihead_loss_fn.train_mode,
                base_mode=self.multihead_loss_fn.base_mode,
                cali_beta=self.multihead_loss_fn.cali_beta,
                dihedral_sin_threshold=self.seal_dihedral_sin_threshold,
                node_mask=real_mask,
            )

        energy_neg = torch.stack([head_energy(neg[i]) for i in range(neg.shape[0])], dim=1)
        delta_neg = None
        if self.delta_composer is not None:
            cols = [
                self._seal_composed_delta(
                    neg[i], x_gt, node_batch_idx, batch_num_nodes, geom_index,
                    update_stats=False, node_mask=real_mask,
                )
                for i in range(neg.shape[0])
            ]
            delta_neg = torch.stack(cols, dim=1)
        if self.seal_train_mode == 'regression':
            return regression_negatives_loss(
                energy_neg,
                energy_gt,
                neg,
                x_gt,
                node_batch_idx,
                batch_num_nodes,
                margin_alpha=self.margin_loss_fn.margin_alpha,
                node_mask=real_mask,
                delta=delta_neg,
            )
        return gold_anchor_loss(
            energy_neg,
            energy_gt,
            neg,
            x_gt,
            node_batch_idx,
            batch_num_nodes,
            margin_ratio=cfg.neg_margin_ratio,
            margin_alpha=self.margin_loss_fn.margin_alpha,
            base_mode=self.margin_loss_fn.base_mode,
            cali_beta=self.margin_loss_fn.cali_beta,
            node_mask=real_mask,
            delta=delta_neg,
        )

    def _seal_dynamic_training_step(
        self, g: dgl.DGLGraph, batch_idx: int, epoch_exact: float
    ):
        opt_task, opt_loss = self.optimizers()
        losses, vf_output, node_batch_idx = self._forward_pass(g)
        x_gt = g.ndata['x_1_true']
        batch_num_nodes = g.batch_num_nodes()

        # The loss net trains on the same task-net forward the task update uses (no second forward).
        x_hat_det = vf_output['x'].detach()

        self.loss_net.train()
        self.toggle_optimizer(opt_loss)

        atom_types = g.ndata['a_1_true'] if self.fake_atoms else None
        pad_mask = fake_atom_mask(atom_types, self.fake_atoms)
        geom_index = self._seal_geom_index(g, node_batch_idx, batch_num_nodes, pad_mask)

        real_mask = None if pad_mask is None else ~pad_mask
        if self.seal_multihead:
            pair = self._loss_net_on_poses(
                g, torch.stack([x_hat_det, x_gt], dim=0), node_batch_idx
            )
            energy_hat, energy_gt = pair[0], pair[1]
        else:
            energy_hat = self.loss_net(**self._loss_net_kwargs(g, x_hat_det, node_batch_idx))
            energy_gt = self.loss_net(**self._loss_net_kwargs(g, x_gt, node_batch_idx))

        if self.seal_multihead:
            loss_loss_net = self.multihead_loss_fn(
                x_hat_det, x_gt, energy_hat, energy_gt,
                node_batch_idx, batch_num_nodes, geom_index,
                node_mask=real_mask,
            )
            margin_stats = self.multihead_loss_fn.last_stats
        else:
            delta_override = self._seal_composed_delta(
                x_hat_det, x_gt, node_batch_idx, batch_num_nodes, geom_index,
                node_mask=real_mask,
            )
            loss_loss_net = self.margin_loss_fn(
                x_hat_det,
                x_gt,
                energy_hat,
                energy_gt,
                node_batch_idx,
                batch_num_nodes,
                g=g,
                epoch_exact=epoch_exact,
                delta_override=delta_override,
                node_mask=real_mask,
            )
            margin_stats = dict(self.margin_loss_fn.last_stats)
            if self.delta_composer is not None:
                margin_stats.update(self.delta_composer.last_stats)

        loss_neg, neg_stats = self._seal_negative_loss(
            g, x_hat_det, x_gt, energy_gt, node_batch_idx, geom_index
        )
        loss_loss_net = loss_loss_net + loss_neg
        self.manual_backward(loss_loss_net)
        self._clip_and_step(opt_loss)
        self.untoggle_optimizer(opt_loss)

        if self.loss_eval_during_dynamic:
            self.loss_net.eval()

        self.toggle_optimizer(opt_task)
        l_sup = self._supervised_total(losses, g.device)
        x_hat = vf_output['x']
        energy_hat_task = self.loss_net(**self._loss_net_kwargs(g, x_hat, node_batch_idx))
        if self.seal_multihead:
            reward = multihead_pose_energy(energy_hat_task, self._pose_head_weights).mean()
        else:
            reward = energy_hat_task.mean()
        loss_energy = reward * self._seal_energy_scale()
        total_loss = l_sup + loss_energy
        self.manual_backward(total_loss)
        self._clip_and_step(opt_task)
        self.untoggle_optimizer(opt_task)
        self.lr_scheduler.step_lr(epoch_exact)

        if self.loss_eval_during_dynamic:
            self.loss_net.train()

        train_log_dict = {'epoch_exact': epoch_exact}
        for key in losses:
            train_log_dict[f'{key}_train_loss'] = losses[key]
        train_log_dict['train_sup_loss'] = l_sup
        train_log_dict['train_energy_loss'] = loss_energy
        train_log_dict['train_loss_net'] = loss_loss_net
        train_log_dict['train_loss_neg'] = loss_neg
        for key, value in neg_stats.items():
            train_log_dict[f'train_{key}'] = value
        if self.seal_multihead:
            train_log_dict['train_seal_multihead'] = loss_loss_net
            if self.seal_train_mode == 'regression':
                train_log_dict['train_seal_regression'] = loss_loss_net
        elif self.seal_train_mode == 'regression':
            train_log_dict['train_seal_regression'] = loss_loss_net
        else:
            train_log_dict['train_seal_margin'] = loss_loss_net
        for k, v in margin_stats.items():
            train_log_dict[f'train_{k}'] = v
        train_log_dict['train_e_diff'] = (energy_hat_task - energy_gt).mean()

        self.log_dict(train_log_dict, sync_dist=True)
        self.log('train_total_loss', total_loss, on_step=True, sync_dist=True)
        # Bar: flow-matching loss and the energy term added to the task-net loss (one per head).
        bar = {'fm': l_sup}
        if self.seal_multihead:
            w = energy_hat_task.new_tensor([float(x) for x in self._pose_head_weights])
            per_head = (energy_hat_task * w).mean(dim=0) * self._seal_energy_scale()
            for name, value in zip(self.seal_head_order, per_head):
                bar[f'e_{name}'] = value
        else:
            bar['e'] = loss_energy
        self.log_dict(bar, prog_bar=True, logger=False, on_step=True, on_epoch=False)
        return total_loss
    
    def validation_step(self, g: dgl.DGLGraph, batch_idx: int):
        losses, vf_output, node_batch_idx = self._forward_pass(g)

        val_log_dict = {
            'epoch_exact': self.last_epoch_exact
        }

        for key in losses:
            val_log_dict[f'{key}_val_loss'] = losses[key]

        total_loss = self._supervised_total(losses, g.device)

        if self.seal_enabled and self.loss_net is not None:
            x_hat = vf_output['x']
            x_gt = g.ndata['x_1_true']
            batch_num_nodes = g.batch_num_nodes()
            atom_types = g.ndata['a_1_true'] if self.fake_atoms else None
            pad_mask = fake_atom_mask(atom_types, self.fake_atoms)
            real_mask = None if pad_mask is None else ~pad_mask
            geom_index = self._seal_geom_index(g, node_batch_idx, batch_num_nodes, pad_mask)
            if self.seal_multihead:
                pair = self._loss_net_on_poses(
                    g, torch.stack([x_hat, x_gt], dim=0), node_batch_idx
                )
                energy_hat, energy_gt = pair[0], pair[1]
            else:
                energy_hat = self.loss_net(**self._loss_net_kwargs(g, x_hat, node_batch_idx))
                energy_gt = self.loss_net(**self._loss_net_kwargs(g, x_gt, node_batch_idx))

            if self.seal_multihead:
                loss_loss_net = self.multihead_loss_fn(
                    x_hat, x_gt, energy_hat, energy_gt,
                    node_batch_idx, batch_num_nodes, geom_index,
                    node_mask=real_mask,
                )
                loss_neg, neg_stats = self._seal_negative_loss(
                    g, x_hat, x_gt, energy_gt, node_batch_idx, geom_index
                )
                loss_loss_net = loss_loss_net + loss_neg
                val_log_dict['val_loss_net'] = loss_loss_net
                val_log_dict['val_loss_neg'] = loss_neg
                for k, v in self.multihead_loss_fn.last_stats.items():
                    val_log_dict[f'val_{k}'] = v
                for key, value in neg_stats.items():
                    val_log_dict[f'val_{key}'] = value
                val_log_dict['val_energy'] = energy_hat.mean()
                val_log_dict['val_e_diff'] = (energy_hat - energy_gt).mean()
            elif self.margin_loss_fn is not None:
                delta_override = self._seal_composed_delta(
                    x_hat, x_gt, node_batch_idx, batch_num_nodes, geom_index,
                    update_stats=False, node_mask=real_mask,
                )
                loss_loss_net = self.margin_loss_fn(
                    x_hat,
                    x_gt,
                    energy_hat,
                    energy_gt,
                    node_batch_idx,
                    batch_num_nodes,
                    g=g,
                    epoch_exact=float(self.last_epoch_exact),
                    delta_override=delta_override,
                    node_mask=real_mask,
                )
                loss_neg, neg_stats = self._seal_negative_loss(
                    g, x_hat, x_gt, energy_gt, node_batch_idx, geom_index
                )
                loss_loss_net = loss_loss_net + loss_neg
                val_log_dict['val_loss_net'] = loss_loss_net
                val_log_dict['val_loss_neg'] = loss_neg
                for k, v in self.margin_loss_fn.last_stats.items():
                    val_log_dict[f'val_{k}'] = v
                for key, value in neg_stats.items():
                    val_log_dict[f'val_{key}'] = value
                val_log_dict['val_energy'] = energy_hat.mean()
                val_log_dict['val_e_diff'] = (energy_hat - energy_gt).mean()

        self.log_dict(val_log_dict, batch_size=g.batch_size, sync_dist=True)
        self.log('val_total_loss', total_loss, batch_size=g.batch_size, on_step=True, sync_dist=True)

        return total_loss

    def _should_run_dedicated_probe(self, epoch_exact: float) -> bool:
        conf = getattr(self, "head_conf", None)
        if conf is None or not conf.cfg.enabled:
            return False
        if float(epoch_exact) < conf.cfg.warmup_epochs:
            return False
        return float(epoch_exact) - float(self.last_probe_marker) >= conf.cfg.probe_interval

    @torch.no_grad()
    def _ranking_counts_on_graph(self, g: dgl.DGLGraph) -> Tuple[torch.Tensor, torch.Tensor]:
        node_batch_idx, _ = get_batch_idxs(g)
        x_gt = g.ndata['x_1_true']
        batch_num_nodes = g.batch_num_nodes()
        atom_types = g.ndata['a_1_true'] if self.fake_atoms else None
        pad_mask = fake_atom_mask(atom_types, self.fake_atoms)
        real_mask = None if pad_mask is None else ~pad_mask
        geom_index = self._seal_geom_index(g, node_batch_idx, batch_num_nodes, pad_mask)
        x_hat, _ = self._vf_predict_x(g, eval_mode=True)
        x_hat = x_hat.detach()
        candidates = [x_hat, x_gt]
        if self.margin_neg_cfg.active:
            def energy_fn(positions):
                e = self.loss_net(**self._loss_net_kwargs(g, positions, node_batch_idx))
                return multihead_pose_energy(e, self._pose_head_weights) if e.dim() == 2 else e
            neg, _ = sample_margin_negatives(
                self.margin_neg_cfg, x_hat, x_gt, node_batch_idx, batch_num_nodes,
                fake_mask=pad_mask, energy_fn=energy_fn,
            )
            candidates.extend(neg[i] for i in range(neg.shape[0]))
        e = self._loss_net_on_poses(
            g, torch.stack(candidates, dim=0), node_batch_idx
        ).transpose(0, 1)
        violations = [
            multihead_raw_margins(
                pose, x_gt, node_batch_idx, batch_num_nodes, geom_index,
                self.seal_head_order, self.seal_dihedral_sin_threshold,
                node_mask=real_mask,
            )
            for pose in candidates
        ]
        v = torch.stack(violations, dim=1)
        return ranking_accuracy(e, v, tie_tol=self.head_conf.cfg.tie_tol)

    @torch.no_grad()
    def _run_dedicated_weight_probe(self, epoch_exact: float) -> None:
        """Rank on a val shard. Checkpoint val settings are not used."""
        conf = self.head_conf
        if self._weight_probe_loader is None:
            self._weight_probe_loader = self.trainer.datamodule.weight_probe_dataloader()
        loader = self._weight_probe_loader
        if loader is None:
            return
        device = self.device
        n_heads = conf.n_heads
        correct = torch.zeros(n_heads, device=device)
        valid = torch.zeros(n_heads, device=device)
        n_mols = torch.zeros((), device=device)
        n_local_batches = 0
        was_training = self.training
        loss_was_training = self.loss_net.training
        vf_was_training = self.vector_field.training
        self.eval()
        self.loss_net.eval()
        try:
            iterator = iter(loader)
            for _ in range(int(conf.cfg.probe_max_batches)):
                try:
                    g = next(iterator)
                except StopIteration:
                    iterator = iter(loader)
                    g = next(iterator)
                g = g.to(device)
                c, v = self._ranking_counts_on_graph(g)
                correct = correct + c
                valid = valid + v
                n_mols = n_mols + float(g.batch_size)
                n_local_batches += 1
        finally:
            self.train(was_training)
            self.loss_net.train(loss_was_training)
            self.vector_field.train(vf_was_training)

        _dist_sum_(correct, valid, n_mols)
        measured: List[float] = []
        counts: List[float] = []
        for k in range(n_heads):
            n_valid = float(valid[k].item())
            counts.append(n_valid)
            measured.append(
                float(correct[k].item()) / n_valid if n_valid > 0.0 else 0.5
            )

        log_dict = {
            "conf_probe_epoch": float(epoch_exact),
            "conf_probe_molecules": float(n_mols.item()),
            "conf_probe_batches_local": float(n_local_batches),
        }
        reason = conf.observe(measured, counts, epoch_exact)
        if reason is None and conf.can_apply(epoch_exact):
            self._apply_conf_weights()
        elif reason is not None and int(self.global_rank) == 0:
            print(f"Weight probe skipped ({reason}); weights unchanged.")
        log_dict.update(conf.metrics())

        for i, name in enumerate(self.seal_head_order):
            log_dict[f"conf_c_{name}"] = measured[i]
            log_dict[f"conf_pose_w_{name}"] = self._pose_head_weights[i]
            log_dict[f"conf_loss_w_{name}"] = self.multihead_loss_fn.head_loss_weights[i]
        self.log_dict(log_dict, batch_size=max(int(n_mols.item()), 1), sync_dist=True)
        self.last_conf_probe = {'step': int(self.global_step), **log_dict}

    def _apply_conf_weights(self) -> None:
        conf = self.head_conf
        if conf.cfg.affects_pose:
            self._pose_head_weights = [
                float(w) for w in conf.pose_weights(self.multihead_pose_prior)
            ]
        if conf.cfg.affects_loss:
            self.multihead_loss_fn.head_loss_weights = tuple(
                float(w) for w in conf.loss_weights(self.multihead_loss_prior)
            )

    def forward(self, g: dgl.DGLGraph):
        losses, _, _ = self._forward_pass(g)
        return losses

    def _forward_pass(self, g: dgl.DGLGraph):
        if self.tasknet == 'megalodon':
            # Same return contract as below: per-modality losses {x, a, c, e}, {'x': x_hat}, node_batch_idx.
            return self.vector_field.forward_train(g, epoch=self.current_epoch)

        batch_size = g.batch_size
        device = g.device

        # check if the attribute loss_fn_dict exists
        # it is necessary to do this here (as opposed to in __init__) beacause
        # to instantiate the loss function class-conditioned weights, the weight
        # tensors need to be on the same device as the graph...seems pretty dumb but that's how it is
        if not hasattr(self, 'loss_fn_dict'):
            self.configure_loss_fns(device=g.device)

        # get batch indicies of every atom and edge
        node_batch_idx, edge_batch_idx = get_batch_idxs(g)

        # create a mask which selects all of the upper triangle edges from the batched graph
        upper_edge_mask = get_upper_edge_mask(g)

        # get initial COM of each molecule and remove the COM from the atom positions
        # this step is now done in MoleculeDataset.__getitem__ method, a necessary adjustment to do OT alignment on
        # the prior during the __getitem__ method
        # init_coms = dgl.readout_nodes(g, feat='x_1_true', op='mean')
        # g.ndata['x_1_true'] = g.ndata['x_1_true'] - init_coms[node_batch_idx]

        # sample molecules from prior
        # we used to sample the prior in the forward pass at training time,
        # but now at training time we sample the prior in the __getitem__ method of MoleculeDataset
        # this is so that we can compute OT alignments in parallel (since they cannot be done in batch)
        # g = self.sample_prior(g, node_batch_idx, upper_edge_mask)

        # sample timepoints for each molecule in the batch
        t = torch.rand(batch_size, device=device).float()

        # construct interpolated molecules
        g = self.vector_field.sample_conditional_path(g, t, node_batch_idx, edge_batch_idx, upper_edge_mask)

        if self.distort_p > 0.0:
            t_mask = (t > self.distort_t)[node_batch_idx]
            distort_mask = torch.rand(g.num_nodes(), 1, device=device) < self.distort_p
            distort_mask = distort_mask & t_mask.unsqueeze(-1)
            g.ndata['x_t'] = g.ndata['x_t'] + torch.randn_like(g.ndata['x_t'])*distort_mask*0.5

        # forward pass for the vector field
        vf_output = self.vector_field(g, t, node_batch_idx=node_batch_idx, upper_edge_mask=upper_edge_mask)

        # get the target (label) for each feature
        targets = {}
        alpha_t_prime = self.interpolant_scheduler.alpha_t_prime(t)
        for feat_idx, feat in enumerate(self.canonical_feat_order):
            # a conditional feature is given, not generated: no target, no loss
            if feat in self.cond_feats:
                continue

            if feat == 'e':
                data_src = g.edata
            else:
                data_src = g.ndata

            # compute the target for endpoint parameterization
            if self.parameterization in ['endpoint', 'dirichlet', 'ctmc']:
                target = data_src[f'{feat}_1_true']
                if feat == "e":
                    target = target[upper_edge_mask]
                if feat in ['a', 'c', 'e']:
                    if self.target_blur == 0.0:
                        target = target.argmax(dim=-1)
                    else:
                        target = target + torch.randn_like(target)*self.target_blur
                        target = fn.softmax(target, dim=-1)
            #  compute the target for vector-field parameterization
            elif self.parameterization == 'vector-field':
                alpha_t_prime_i = alpha_t_prime[:, feat_idx]
                x_1 = data_src[f'{feat}_1_true']
                x_0 = data_src[f'{feat}_0']

                if feat == 'e':
                    alpha_t_prime_i = alpha_t_prime_i[edge_batch_idx][upper_edge_mask].unsqueeze(-1)
                    x_1 = x_1[upper_edge_mask]
                    x_0 = x_0[upper_edge_mask]
                else:
                    alpha_t_prime_i = alpha_t_prime_i[node_batch_idx].unsqueeze(-1)

                target = alpha_t_prime_i*(x_1 - x_0)

            # for CTMC parameterization, we do not apply loss on already unmasked features
            if self.parameterization == 'ctmc' and feat in ['a', 'c', 'e']:
                if feat == 'e':
                    xt_idxs = data_src[f'{feat}_t'][upper_edge_mask].argmax(-1)
                else:
                    xt_idxs = data_src[f'{feat}_t'].argmax(-1)
                # note that we use the default ignore_index of the CrossEntropyLoss class here
                target[ xt_idxs != self.n_cat_dict[feat] ] = -100 # set the target to ignore_index when the feature is already unmasked in xt

            targets[feat] = target

        # get the time-dependent loss weights if necessary
        if self.time_scaled_loss:
            time_weights = self.interpolant_scheduler.loss_weights(t)
            
        # compute losses
        losses = {}
        for feat_idx, feat in enumerate(self.canonical_feat_order):
            if feat in self.cond_feats:
                continue

            if self.time_scaled_loss:
                weight = time_weights[:, feat_idx]
                if feat == 'e':
                    weight = weight[edge_batch_idx][upper_edge_mask]
                else:
                    weight = weight[node_batch_idx]
                weight = weight.unsqueeze(-1)
            else:
                weight = 1.0

            # compute the losses
            target = targets[feat]
            losses[feat] = self.loss_fn_dict[feat](vf_output[feat], target)*weight

            # when time_scaled_loss is True, we set the reduction to 'none' so that each training example can be scaled by the time-dependent weight.
            # however, this means that we also need to do the reduction ourselves here.
            if self.time_scaled_loss:
                losses[feat] = losses[feat].mean()

        return losses, vf_output, node_batch_idx
    
    def sample_prior(self, g, node_batch_idx: torch.Tensor, upper_edge_mask: torch.Tensor):
        """Sample from the prior distribution of the ligand."""
        # sample atom positions from prior
        # TODO: we should set the standard deviation of atom position prior to be like the average distance to the COM in the training set
        # or perhaps the average distance to COM for molecules with the same number of atoms
        num_nodes = g.num_nodes()
        device = g.device

        
        # sample the prior for node features
        for feat in self.node_feats:
            prior_type = self.prior_config[feat]['type']
            prior_fn = inference_prior_register[prior_type]
            # I tried to design consistent interface for prior functions, but it's not perfect
            # hence the need for the following two if statements
            if feat == 'x':
                args = [g, node_batch_idx,]
            else:
                args = [num_nodes, self.n_cat_dict[feat],]

            if feat == 'c' and self.prior_config[feat]['type'] == 'c-given-a':
                args.append(g.ndata['a_0'])

            kwargs = self.prior_config[feat]['kwargs']
            g.ndata[f'{feat}_0'] = prior_fn(*args, **kwargs).to(device)

        # sample the prior for edge features
        g.edata['e_0'] = edge_prior(upper_edge_mask, 
                                    self.prior_config['e'], 
                                    explicit_aromaticity=self.explicit_aromaticity).to(device)
            
        return g
    

    def _seal_aux_loss_params(self):
        """Trainable params outside loss_net that belong to the loss optimizer (mixers)."""
        params = []
        if getattr(self, 'delta_composer', None) is not None and self.delta_composer.has_parameters():
            params += list(self.delta_composer.parameters())
        return params

    def configure_optimizers(self):
        try:
            weight_decay = self.lr_scheduler_config['weight_decay']
        except KeyError:
            weight_decay = 0

        if self.tasknet == 'megalodon':
            # Megalodon's own optimizer and per-step LR schedule for the task-net.
            from flowmol.models.megalodon_tasknet import MegalodonLR
            opt_task = self.vector_field.make_optimizer()
            self._task_optimizer = opt_task
            self.lr_scheduler = MegalodonLR(opt_task, self.vector_field.lr_scheduler_params,
                                            lambda: self.batches_per_epoch)
            if self.seal_enabled and self.seal_type == 'dynamic':
                opt_loss = optim.Adam(
                    list(self.loss_net.parameters()) + self._seal_aux_loss_params(),
                    lr=self.seal_lr_loss,
                    weight_decay=weight_decay,
                )
                return [opt_task, opt_loss]
            return opt_task

        if self.seal_enabled and self.seal_type == 'dynamic':
            opt_task = optim.Adam(
                self.vector_field.parameters(),
                lr=self.lr_scheduler_config['base_lr'],
                weight_decay=weight_decay,
            )
            opt_loss = optim.Adam(
                list(self.loss_net.parameters()) + self._seal_aux_loss_params(),
                lr=self.seal_lr_loss,
                weight_decay=weight_decay,
            )
            self.lr_scheduler = LRScheduler(
                model=self, optimizer=opt_task, **self.lr_scheduler_config
            )
            return [opt_task, opt_loss]

        params = filter(lambda p: p.requires_grad, self.parameters())
        optimizer = optim.Adam(params, lr=self.lr_scheduler_config['base_lr'], weight_decay=weight_decay)
        self.lr_scheduler = LRScheduler(model=self, optimizer=optimizer, **self.lr_scheduler_config)
        return optimizer

    def build_n_atoms_dist(self, n_atoms_hist_file: str):
        """Builds the distribution of the number of atoms in a ligand."""
        n_atoms, n_atom_counts = torch.load(n_atoms_hist_file, weights_only=False)
        n_atoms_prob = n_atom_counts / n_atom_counts.sum()
        self.n_atoms_dist = torch.distributions.Categorical(probs=n_atoms_prob)
        self.n_atoms_map = n_atoms

    def sample_n_atoms(self, n_molecules: int, **kwargs):
        """Draw samples from the distribution of the number of atoms in a ligand."""
        n_atoms = self.n_atoms_dist.sample((n_molecules,), **kwargs)
        return self.n_atoms_map[n_atoms]

    def sample_random_sizes(self, n_molecules: int, device="cuda:0",
    stochasticity=None, high_confidence_threshold=None, 
    xt_traj=False, ep_traj=False, **kwargs):
        """Sample n_moceules with the number of atoms sampled from the distribution of the training set."""
        if self.cond_feats:
            raise ValueError('a conditional model samples from given molecules: use sample(cond_graph=...)')

        # get the number of atoms that will be in each molecules
        atoms_per_molecule = self.sample_n_atoms(n_molecules).to(device)

        return self.sample(atoms_per_molecule, 
            device=device,  
            stochasticity=stochasticity, 
            high_confidence_threshold=high_confidence_threshold,
            xt_traj=xt_traj,
            ep_traj=ep_traj, **kwargs)
    

    @torch.no_grad()
    def sample(self, n_atoms: torch.Tensor = None, n_timesteps: int = None, device="cuda:0",
        stochasticity=None, high_confidence_threshold=None, xt_traj=False, ep_traj=False,
        prior=None, cond_graph: dgl.DGLGraph = None,
        **kwargs):
        """Sample molecules with the given number of atoms.

        Args:
            n_atoms (torch.Tensor): Tensor of shape (batch_size,) containing the number of atoms in each molecule.
            cond_graph (dgl.DGLGraph): conditional runs (self.cond_feats) only. A batch of real molecules
                carrying the given features as {feat}_1_true; n_atoms is taken from it. Only the generated
                features are sampled from the prior, so for cond_feats=[a, c, e] this is conformer generation.
        """
        if cond_graph is not None and not self.cond_feats:
            raise ValueError('cond_graph needs a model trained with cond_feats')
        if cond_graph is None and self.cond_feats:
            raise ValueError(f'this model generates only {self.gen_feats}: sampling needs cond_graph')
        if (n_atoms is None) == (cond_graph is None):
            raise ValueError('pass exactly one of n_atoms and cond_graph')
        if self.tasknet == 'megalodon':
            # n_timesteps=None -> Megalodon's own sampling steps (interpolant.timesteps).
            g = self.vector_field.sample_graph(n_atoms, n_timesteps=n_timesteps)
            g.edata['ue_mask'] = get_upper_edge_mask(g)
            g = g.to('cpu')
            return [SampledMolecule(g_i, self.atom_type_map, ctmc_mol=False, fake_atoms=False,
                                    exclude_charges=self.exclude_charges,
                                    explicit_aromaticity=self.explicit_aromaticity)
                    for g_i in dgl.unbatch(g)]

        if n_timesteps is None:
            n_timesteps = self.default_n_timesteps

        if xt_traj or ep_traj:
            visualize = True
        else:
            visualize = False

        if cond_graph is not None:
            # the given molecules already carry the graph we sample on
            g = cond_graph.to(device)
            n_atoms = g.batch_num_nodes()
        else:
            # get the edge indicies for each unique number of atoms
            edge_idxs_dict = {}
            for n_atoms_i in torch.unique(n_atoms):
                edge_idxs_dict[int(n_atoms_i)] = build_edge_idxs(n_atoms_i)

            # construct a graph for each molecule
            g = []
            for n_atoms_i in n_atoms:
                edge_idxs = edge_idxs_dict[int(n_atoms_i)]
                g_i = dgl.graph((edge_idxs[0], edge_idxs[1]), num_nodes=n_atoms_i, device=device)
                g.append(g_i)

            # batch the graphs
            g = dgl.batch(g)

        batch_size = n_atoms.shape[0]

        # get upper edge mask
        upper_edge_mask = get_upper_edge_mask(g)

        # compute node_batch_idx
        node_batch_idx, edge_batch_idx = get_batch_idxs(g)

        # sample molecules from prior
        if prior is None:
            g = self.sample_prior(g, node_batch_idx, upper_edge_mask)
        else:
            g.ndata['x_0'] = prior['x_0'].to(g.device)
            g.ndata['a_0'] = prior['a_0'].to(g.device)
            g.ndata['c_0'] = prior['c_0'].to(g.device)
            g.edata['e_0'] = prior['e_0'].to(g.device)

            if prior['fake_atoms'] and not self.fake_atom_p > 0:
                # prior uses fake atoms but the model does not, so we need to drop the fake atom type
                g.ndata['a_0'] = g.ndata['a_0'][:, 1:] # drop one atom type
            elif not prior['fake_atoms'] and self.fake_atom_p > 0:
                # prior does not use fake atoms but the model does, so we need to add a fake atom type
                g.ndata['a_0'] = torch.cat([torch.zeros(g.ndata['a_0'].shape[0], 1, device=g.device), g.ndata['a_0']], dim=-1)

        # A given feature starts (and stays) at its ground-truth value. integrate() sets {feat}_t = {feat}_0
        # and CTMCVectorField.step leaves it alone, so writing {feat}_0 here holds it for the whole trajectory.
        # {feat}_1_true is one-hot without the mask token, which {feat}_t carries as an all-zero last channel.
        for feat in self.cond_feats:
            data_src = g.edata if feat == 'e' else g.ndata
            idxs = data_src[f'{feat}_1_true'].argmax(dim=-1)
            data_src[f'{feat}_0'] = fn.one_hot(idxs, num_classes=self.n_cat_dict[feat] + 1).float()

        # integrate trajectories
        integrate_kwargs = {
            'upper_edge_mask': upper_edge_mask,
            'n_timesteps': n_timesteps,
            'visualize': visualize
        }
        if self.parameterization == 'ctmc':
            integrate_kwargs['stochasticity'] = stochasticity
            integrate_kwargs['high_confidence_threshold'] = high_confidence_threshold

        itg_result = self.vector_field.integrate(g, node_batch_idx, **integrate_kwargs, **kwargs)

        if visualize:
            g, traj_frames = itg_result
        else:
            g = itg_result

        g.edata['ue_mask'] = upper_edge_mask
        g = g.to('cpu')

        if self.parameterization == 'ctmc':
            ctmc_mol = True
        else:
            ctmc_mol = False


        molecules = []
        for mol_idx, g_i in enumerate(dgl.unbatch(g)):

            args = [g_i, self.atom_type_map]
            if visualize:
                args.append(traj_frames[mol_idx])

            molecules.append(SampledMolecule(*args, 
                ctmc_mol=ctmc_mol, 
                fake_atoms=self.fake_atoms,
                build_xt_traj=xt_traj,
                build_ep_traj=ep_traj,
                exclude_charges=self.exclude_charges,
                explicit_aromaticity=self.explicit_aromaticity,
            ))

        return molecules
