from typing import Dict, List, Optional, Tuple
import torch
import torch.optim as optim
import torch.nn as nn
import pytorch_lightning as pl
import dgl
import torch.nn.functional as fn
from torch.distributions import Exponential
from pathlib import Path
from dataclasses import replace
import csv

from flowmol.models.lr_scheduler import LRScheduler
from flowmol.models.interpolant_scheduler import InterpolantScheduler
from flowmol.models.vector_field import EndpointVectorField, VectorField, DirichletVectorField
from flowmol.models.ctmc_vector_field import CTMCVectorField
from lossnet.lossnet import build_lossnet
from lossnet.features import (
    LossNetInput,
    gold_candidate,
    noisy_state,
    predicted_candidate,
    real_atom_mask,
)
from lossnet.loss import (
    MultiHeadLoss,
    SingleHeadLoss,
    gold_anchor_loss,
    multihead_gold_anchor_loss,
    multihead_pose_energy,
    regression_negatives_loss,
)
from lossnet.margin.scalar import ScalarDelta
from lossnet.margin.delta_compose import build_delta_composer, compute_delta_terms
from lossnet.margin.geom_metrics import build_geometry_index
from lossnet.margin.multihead import DEFAULT_HEAD_ORDER, multihead_raw_margins
from lossnet.negative.sampling import NegativeConfig, sample_negatives
from lossnet.head_confidence import (
    ConfidenceConfig,
    HeadConfidence,
    all_reduce_counts,
    ranking_accuracy,
)

from flowmol.data_processing.utils import build_edge_idxs, get_upper_edge_mask, get_batch_idxs
from flowmol.data_processing.priors import uniform_simplex_prior, biased_simplex_prior, batched_rigid_alignment, rigid_alignment
from flowmol.data_processing.priors import inference_prior_register, edge_prior
from flowmol.analysis.molecule_builder import SampledMolecule
from flowmol.analysis.metrics import SampleAnalyzer
from einops import rearrange

# Top-level seal_config keys; groups (lossnet, margin, negative, confidence) are dicts.
SEAL_CONFIG_KEYS = (
    'type', 'head_mode', 'head_order', 'head_loss_weights', 'head_pose_weights',
    'energy_weight', 'lr_loss', 'anneal', 'seed',
    'lossnet', 'margin', 'negative', 'confidence',
)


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
                 sample_functional_validity: bool = True, # REOS / ring metrics on those samples; the reference is GEOM-drugs train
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
                 seal_config: Optional[dict] = None,
                 ):
        super().__init__()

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
            repo_root = Path(__file__).parents[3]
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

        self.vector_field = vector_field_class(n_atom_types=self.n_atom_types,
                                           canonical_feat_order=self.canonical_feat_order,
                                           interpolant_scheduler=self.interpolant_scheduler, 
                                           n_charges=n_atom_charges, 
                                           n_bond_types=self.n_bond_types,
                                           exclude_charges=self.exclude_charges,
                                           fake_atoms=self.fake_atoms,
                                           **vector_field_config)

        # SEAL loss-net (optional). See configs/qm9/*.yml for the seal_config layout.
        self.seal_config = dict(seal_config or {})
        unknown = set(self.seal_config) - set(SEAL_CONFIG_KEYS)
        if unknown:
            raise ValueError(f"Unknown seal_config keys: {sorted(unknown)}")
        self.seal_type = self.seal_config.get('type', 'baseline')
        if self.seal_type not in ('baseline', 'static', 'dynamic'):
            raise ValueError(f"seal_config.type must be baseline, static or dynamic, got {self.seal_type!r}")
        self.seal_enabled = self.seal_type != 'baseline'
        self.loss_net = None
        if self.seal_enabled:
            if self.parameterization != 'ctmc':
                raise ValueError('The SEAL loss-net reads CTMC noisy states; set parameterization: ctmc')
            if self.exclude_charges:
                raise ValueError('The SEAL loss-net needs atom charge inputs and predictions')
            self._init_seal()

        self.sample_interval = sample_interval # how often to sample molecules from the model, measured in epochs
        self.n_mols_to_sample = n_mols_to_sample # how many molecules to sample from the model during each sample/eval step during training
        self.sample_functional_validity = sample_functional_validity
        self.last_sample_marker = 0 # this is the epoch_exact value of the last time we sampled molecules from the model
        self.sample_analyzer = SampleAnalyzer(processed_data_dir=processed_data_dir, verbose=False)


        # record the last epoch value for training steps -  this is really hacky but it lets me
        # align the validation losses with the correspoding training epoch value on W&B
        self.last_epoch_exact = 0

        # validation means are appended here as CSV when set (train.py points it at the run directory)
        self.val_metrics_file = None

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

    def _init_seal(self):
        cfg = self.seal_config
        lossnet_cfg = dict(cfg.get('lossnet') or {})
        margin_cfg = dict(cfg.get('margin') or {})

        # single: one energy. multi: one energy per geometry term in head_order.
        head_mode = str(cfg.get('head_mode', 'single')).lower()
        if head_mode not in ('single', 'multi'):
            raise ValueError(f"seal_config.head_mode must be single or multi, got {head_mode!r}")
        self.seal_multihead = head_mode == 'multi'
        head_order = cfg.get('head_order', DEFAULT_HEAD_ORDER)
        if isinstance(head_order, str):
            head_order = tuple(t.strip() for t in head_order.split(',') if t.strip())
        self.seal_head_order = tuple(head_order)
        n_heads = len(self.seal_head_order) if self.seal_multihead else 1

        self.seal_candidate_categories = lossnet_cfg.get('candidate_categories', 'pred')
        if self.seal_candidate_categories not in ('pred', 'gold'):
            raise ValueError('seal_config.lossnet.candidate_categories must be pred or gold')
        # Keep the task-net / data RNG stream identical across baseline, single and multi runs.
        # The loss-net is built on CPU, so only the CPU generator is reseeded (and then restored);
        # torch.manual_seed would also reseed CUDA, which fork_rng(devices=[]) does not restore.
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(int(cfg.get('seed', 12345)))
            self.loss_net = build_lossnet(lossnet_cfg, self.n_cat_dict, n_heads)

        self.seal_energy_weight = float(cfg.get('energy_weight', 1e-3))
        self.seal_lr_loss = float(cfg.get('lr_loss', 1e-4))
        self.seal_anneal = bool(cfg.get('anneal', False))

        margin_ratio = float(margin_cfg.get('ratio', 1.0))
        base_mode = margin_cfg.get('base_mode', 'hinge')
        cali_beta = float(margin_cfg.get('cali_beta', 1.0))
        self.seal_clash_scale = float(margin_cfg.get('clash_scale', 0.8))
        self.seal_dihedral_sin_threshold = float(margin_cfg.get('dihedral_sin_threshold', 0.1))
        self.single_loss_fn = None
        self.multihead_loss_fn = None
        self.delta_composer = None
        self.head_conf = None
        if self.seal_multihead:
            h = len(self.seal_head_order)
            self.multihead_margin_scales = [float(s) for s in margin_cfg.get('scales', [1.0] * h)]
            self.multihead_loss_prior = [float(w) for w in cfg.get('head_loss_weights', [1.0] * h)]
            self.multihead_pose_prior = [float(w) for w in cfg.get('head_pose_weights', [1.0] * h)]
            self.multihead_loss_fn = MultiHeadLoss(
                head_order=self.seal_head_order,
                margin_scales=self.multihead_margin_scales,
                head_loss_weights=self.multihead_loss_prior,
                margin_ratio=margin_ratio,
                base_mode=base_mode,
                cali_beta=cali_beta,
                gt_energy_anchor_weight=float(margin_cfg.get('gt_anchor_weight', 0.0)),
                dihedral_sin_threshold=self.seal_dihedral_sin_threshold,
            )
            self._pose_head_weights = list(self.multihead_pose_prior)
            self.head_conf = HeadConfidence(ConfidenceConfig.from_config(cfg.get('confidence')), n_heads=h)
        else:
            delta = ScalarDelta(
                delta_mode=margin_cfg.get('delta_mode', 'rmse'),
                alpha=float(margin_cfg.get('alpha', 1.0)),
                ff_beta=float(margin_cfg.get('ff_beta', 0.0)),
                ff_warmup_epochs=float(margin_cfg.get('ff_warmup_epochs', 1.0)),
                ff_fail_rate_disable=float(margin_cfg.get('ff_fail_rate_disable', 0.5)),
                ff_fail_min_samples=int(margin_cfg.get('ff_fail_min_samples', 64)),
                atom_type_map=self.atom_type_map,
                fake_atoms=self.fake_atoms,
                explicit_aromaticity=self.explicit_aromaticity,
            )
            self.single_loss_fn = SingleHeadLoss(
                delta,
                train_mode=margin_cfg.get('train_mode', 'margin'),
                margin_ratio=margin_ratio,
                base_mode=base_mode,
                cali_beta=cali_beta,
            )
            self.delta_composer = build_delta_composer(margin_cfg)

        self.negative_cfg = NegativeConfig.from_config(cfg.get('negative'), default_margin_ratio=margin_ratio)
        self._negative_logged = False

        geom_terms = set()
        if self.delta_composer is not None:
            geom_terms.update(t for t in self.delta_composer.terms if t != 'rmse')
        if self.seal_multihead:
            geom_terms.update(t for t in self.seal_head_order if t != 'rmse')
        self.seal_needs_geom = len(geom_terms) > 0
        self.seal_needs_clash = 'clash' in geom_terms

        if self.seal_type == 'dynamic':
            self.automatic_optimization = False
        else:  # static: the loss-net stays at its initial weights
            for param in self.loss_net.parameters():
                param.requires_grad = False

    def on_train_start(self):
        if self.seal_type == 'static' and self.loss_net is not None:
            self.loss_net.eval()

    def _supervised_total(self, losses: Dict[str, torch.Tensor], device) -> torch.Tensor:
        total_loss = torch.zeros(1, device=device, requires_grad=False)
        for feat in self.canonical_feat_order:
            total_loss = total_loss + self.total_loss_weights[feat] * losses[feat]
        return total_loss

    def _seal_energy_scale(self) -> float:
        scale = self.seal_energy_weight
        if self.seal_anneal and self.trainer is not None:
            max_epochs = max(int(self.trainer.max_epochs or 1), 1)
            scale = scale * float(self.current_epoch + 1) / float(max_epochs)
        return scale

    def _seal_reward(self, energy: torch.Tensor) -> torch.Tensor:
        """(B,) energy the task-net minimizes; multi-head energies are pose-weighted."""
        if energy.dim() == 2:
            return multihead_pose_energy(energy, self._pose_head_weights)
        return energy

    def _seal_task_energy(self, energy: torch.Tensor) -> torch.Tensor:
        """Energy term of the task-net loss, before the energy weight."""
        if self.seal_type == 'static':
            return energy.mean()
        return self._seal_reward(energy).mean()

    def _seal_inputs(self, g: dgl.DGLGraph, vf_output: Dict[str, torch.Tensor],
                     condition: Optional[Dict[str, torch.Tensor]]) -> Tuple[LossNetInput, LossNetInput]:
        """(prediction, gold) loss-net inputs sharing the noisy state of one forward."""
        real = real_atom_mask(g, self.fake_atoms)
        condition = condition if self.loss_net.condition_on_input else None
        pred = predicted_candidate(g, vf_output, get_upper_edge_mask(g), self.seal_candidate_categories)
        return (LossNetInput(g=g, candidate=pred, condition=condition, real=real),
                LossNetInput(g=g, candidate=gold_candidate(g), condition=condition, real=real))

    @staticmethod
    def _detached(inp: LossNetInput) -> LossNetInput:
        return replace(inp, candidate={k: v.detach() for k, v in inp.candidate.items()})

    def _real_mask(self, inp: LossNetInput) -> Optional[torch.Tensor]:
        return inp.real if self.fake_atoms else None

    def _clip_and_step(self, optimizer):
        if self.trainer is not None and self.trainer.gradient_clip_val:
            self.clip_gradients(
                optimizer,
                gradient_clip_val=self.trainer.gradient_clip_val,
                gradient_clip_algorithm=self.trainer.gradient_clip_algorithm or 'norm',
            )
        optimizer.step()
        optimizer.zero_grad()

    def training_step(self, g: dgl.DGLGraph, batch_idx: int):

        # check if self has the attribute batches_per_epoch
        if not hasattr(self, 'batches_per_epoch'):
            self.batches_per_epoch = len(self.trainer.train_dataloader)

        # compute epoch as a float
        epoch_exact = self.current_epoch + batch_idx/self.batches_per_epoch
        self.last_epoch_exact = epoch_exact

        # update the learning rate
        self.lr_scheduler.step_lr(epoch_exact)

        # compute losses
        if self.seal_type == 'dynamic':
            return self._seal_dynamic_training_step(g, batch_idx, epoch_exact)

        losses, vf_output, node_batch_idx, condition = self._forward_pass(g)

        # create a dictionary of values to log
        train_log_dict = {}
        train_log_dict['epoch_exact'] = epoch_exact

        for key in losses:
            train_log_dict[f'{key}_train_loss'] = losses[key]

        fm_loss = self._supervised_total(losses, g.device)
        total_loss, loss_energy = fm_loss, None
        if self.seal_type == 'static':
            pred, _ = self._seal_inputs(g, vf_output, condition)
            energy_hat = self.loss_net(pred)
            loss_energy = self._seal_task_energy(energy_hat) * self._seal_energy_scale()
            total_loss = fm_loss + loss_energy
            train_log_dict['train_e_diff'] = energy_hat.mean()

        self.log_dict(train_log_dict, sync_dist=True)
        self._log_train_losses(total_loss, fm_loss, loss_energy)

        return total_loss

    def _log_train_losses(self, total_loss, fm_loss, energy_loss=None):
        """Per-step losses, also shown on the train progress bar (see train.py)."""
        self.log('train_total_loss', total_loss, prog_bar=True, on_step=True, sync_dist=True)
        self.log('train_fm_loss', fm_loss, prog_bar=True, on_step=True, sync_dist=True)
        if energy_loss is not None:
            self.log('train_energy_loss', energy_loss, prog_bar=True, on_step=True, sync_dist=True)

    def _seal_geom_index(self, g, node_batch_idx, batch_num_nodes, real):
        """Build bond/angle/dihedral/clash index from GT topology for this batch."""
        if not getattr(self, 'seal_needs_geom', False):
            return None
        return build_geometry_index(
            g,
            node_batch_idx,
            batch_num_nodes,
            atom_type_map=self.atom_type_map,
            clash_scale=self.seal_clash_scale,
            real_mask=real if self.fake_atoms else None,
            need_clash=self.seal_needs_clash,
        )

    def _seal_composed_delta(
        self, positions, x_gt, node_batch_idx, batch_num_nodes, geom_index,
        update_stats=True, node_mask=None,
    ):
        """Composed single-head margin delta, or None when no composer is configured."""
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
        anchor: LossNetInput,
        x_gt: torch.Tensor,
        energy_gt: torch.Tensor,
        node_batch_idx: torch.Tensor,
        geom_index=None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Gold-anchor loss over negatives built from ``anchor``'s coordinates. Dynamic only.

        Negatives keep the anchor's categories and noisy state; only coordinates move.
        """
        cfg = self.negative_cfg
        x_ref = anchor.candidate['x']
        if self.seal_type != 'dynamic' or not cfg.active:
            return x_ref.new_zeros(()), {}

        if not self._negative_logged:
            rank = 0
            if self.trainer is not None:
                rank = int(getattr(self.trainer, 'global_rank', 0) or 0)
            if rank == 0:
                print(cfg.summary())
            self._negative_logged = True

        batch_num_nodes = anchor.g.batch_num_nodes()
        real_mask = self._real_mask(anchor)
        pad_mask = None if real_mask is None else ~real_mask

        def energy_fn(positions: torch.Tensor) -> torch.Tensor:
            # Langevin sampling needs a scalar energy; multi-head energies are pose-weighted.
            return self._seal_reward(self.loss_net(anchor.with_positions(positions)))

        neg, _mode_ids = sample_negatives(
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

        energy_neg = torch.stack(
            [self.loss_net(anchor.with_positions(neg[i])) for i in range(neg.shape[0])], dim=1
        )  # (B, K) or (B, K, H)
        if self.seal_multihead:
            return multihead_gold_anchor_loss(
                energy_neg,
                energy_gt,
                neg,
                x_gt,
                node_batch_idx,
                batch_num_nodes,
                geom_index,
                head_order=self.seal_head_order,
                margin_scales=self.multihead_margin_scales,
                head_loss_weights=self.multihead_loss_fn.head_loss_weights,
                margin_ratio=cfg.margin_ratio,
                base_mode=self.multihead_loss_fn.base_mode,
                cali_beta=self.multihead_loss_fn.cali_beta,
                dihedral_sin_threshold=self.seal_dihedral_sin_threshold,
                node_mask=real_mask,
            )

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
        loss_fn = self.single_loss_fn
        if loss_fn.train_mode == 'regression':
            return regression_negatives_loss(
                energy_neg,
                energy_gt,
                neg,
                x_gt,
                node_batch_idx,
                batch_num_nodes,
                margin_alpha=loss_fn.delta.alpha,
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
            margin_ratio=cfg.margin_ratio,
            margin_alpha=loss_fn.delta.alpha,
            base_mode=loss_fn.base_mode,
            cali_beta=loss_fn.cali_beta,
            node_mask=real_mask,
            delta=delta_neg,
        )

    def _seal_lossnet_loss(self, pred: LossNetInput, gold: LossNetInput, node_batch_idx,
                           geom_index, epoch_exact: float, update_stats: bool):
        """Loss-net objective on (pred, gold) plus negatives. Gradients reach the loss-net only
        through energies, so pass a detached ``pred`` when training the loss-net."""
        g = pred.g
        x_hat = pred.candidate['x']
        x_gt = gold.candidate['x']
        batch_num_nodes = g.batch_num_nodes()
        real_mask = self._real_mask(pred)
        energy_hat = self.loss_net(pred)
        energy_gt = self.loss_net(gold)
        if self.seal_multihead:
            loss = self.multihead_loss_fn(
                x_hat, x_gt, energy_hat, energy_gt,
                node_batch_idx, batch_num_nodes, geom_index,
                node_mask=real_mask,
            )
            stats = dict(self.multihead_loss_fn.last_stats)
        else:
            delta_override = self._seal_composed_delta(
                x_hat, x_gt, node_batch_idx, batch_num_nodes, geom_index,
                update_stats=update_stats, node_mask=real_mask,
            )
            loss = self.single_loss_fn(
                x_hat, x_gt, energy_hat, energy_gt,
                node_batch_idx, batch_num_nodes,
                g=g,
                epoch_exact=epoch_exact,
                delta_override=delta_override,
                node_mask=real_mask,
            )
            stats = dict(self.single_loss_fn.last_stats)
            if self.delta_composer is not None and update_stats:
                stats.update(self.delta_composer.last_stats)
        loss_neg, neg_stats = self._seal_negative_loss(pred, x_gt, energy_gt, node_batch_idx, geom_index)
        return loss + loss_neg, loss_neg, energy_hat, energy_gt, stats, neg_stats

    def _seal_dynamic_training_step(
        self, g: dgl.DGLGraph, batch_idx: int, epoch_exact: float
    ):
        """SEAL-dynamic on one task forward (Algorithm 1 of SEAL-pose):
        1. loss-net step on the detached prediction, theta_{t-1} -> theta_t
        2. task step on the same forward, scored by the frozen theta_t
        """
        opt_task, opt_loss = self.optimizers()
        losses, vf_output, node_batch_idx, condition = self._forward_pass(g)
        pred, gold = self._seal_inputs(g, vf_output, condition)
        geom_index = self._seal_geom_index(g, node_batch_idx, g.batch_num_nodes(), pred.real)

        self.loss_net.train()
        self.toggle_optimizer(opt_loss)
        loss_loss_net, loss_neg, _, energy_gt, margin_stats, neg_stats = self._seal_lossnet_loss(
            self._detached(pred), gold, node_batch_idx, geom_index, epoch_exact, update_stats=True
        )
        self.manual_backward(loss_loss_net)
        self._clip_and_step(opt_loss)
        self.untoggle_optimizer(opt_loss)

        self.loss_net.eval()
        self.loss_net.requires_grad_(False)
        try:
            self.toggle_optimizer(opt_task)
            l_sup = self._supervised_total(losses, g.device)
            energy_hat_task = self.loss_net(pred)
            loss_energy = self._seal_task_energy(energy_hat_task) * self._seal_energy_scale()
            total_loss = l_sup + loss_energy
            self.manual_backward(total_loss)
            self._clip_and_step(opt_task)
            self.untoggle_optimizer(opt_task)
        finally:
            self.loss_net.requires_grad_(True)
            self.loss_net.train()
        self.lr_scheduler.step_lr(epoch_exact)

        train_log_dict = {'epoch_exact': epoch_exact}
        for key in losses:
            train_log_dict[f'{key}_train_loss'] = losses[key]
        train_log_dict['train_loss_net'] = loss_loss_net
        train_log_dict['train_loss_neg'] = loss_neg
        for key, value in neg_stats.items():
            train_log_dict[f'train_{key}'] = value
        if self.seal_multihead:
            train_log_dict['train_seal_multihead'] = loss_loss_net
        elif self.single_loss_fn.train_mode == 'regression':
            train_log_dict['train_seal_regression'] = loss_loss_net
        else:
            train_log_dict['train_seal_margin'] = loss_loss_net
        for k, v in margin_stats.items():
            train_log_dict[f'train_{k}'] = v
        train_log_dict['train_e_diff'] = (energy_hat_task - energy_gt).mean()

        self.log_dict(train_log_dict, sync_dist=True)
        self._log_train_losses(total_loss, l_sup, loss_energy)
        return total_loss
    
    def validation_step(self, g: dgl.DGLGraph, batch_idx: int):
        losses, vf_output, node_batch_idx, condition = self._forward_pass(g)

        val_log_dict = {
            'epoch_exact': self.last_epoch_exact
        }

        for key in losses:
            val_log_dict[f'{key}_val_loss'] = losses[key]

        # val_total_loss (the checkpoint monitor) is the task-net objective: flow loss plus,
        # with SEAL, the weighted loss-net energy of the prediction.
        total_loss = self._supervised_total(losses, g.device)
        val_log_dict['val_fm_loss'] = total_loss

        if self.seal_enabled:
            pred, gold = self._seal_inputs(g, vf_output, condition)
            geom_index = self._seal_geom_index(g, node_batch_idx, g.batch_num_nodes(), pred.real)
            loss_loss_net, loss_neg, energy_hat, energy_gt, stats, neg_stats = self._seal_lossnet_loss(
                pred, gold, node_batch_idx, geom_index, float(self.last_epoch_exact), update_stats=False
            )
            loss_energy = self._seal_task_energy(energy_hat) * self._seal_energy_scale()
            total_loss = total_loss + loss_energy
            val_log_dict['val_energy_loss'] = loss_energy
            val_log_dict['val_loss_net'] = loss_loss_net
            val_log_dict['val_loss_neg'] = loss_neg
            for k, v in stats.items():
                val_log_dict[f'val_{k}'] = v
            for key, value in neg_stats.items():
                val_log_dict[f'val_{key}'] = value
            val_log_dict['val_energy'] = energy_hat.mean()
            val_log_dict['val_e_diff'] = (energy_hat - energy_gt).mean()

            if self.seal_multihead and self.head_conf is not None and batch_idx == 0:
                self._maybe_probe_confidence(pred, node_batch_idx, geom_index)

        self.log_dict(val_log_dict, batch_size=g.batch_size, sync_dist=True)
        self.log('val_total_loss', total_loss, batch_size=g.batch_size, sync_dist=True)
        self._accumulate_val({**val_log_dict, 'val_total_loss': total_loss}, g.batch_size)

        return total_loss

    def on_validation_epoch_start(self):
        self._val_sums, self._val_counts = {}, {}

    def _checkpoint_monitor(self):
        """(metric, mode, best so far) of the checkpoint callback; best is restored on resume."""
        cb = self.trainer.checkpoint_callback
        if cb is None or not cb.monitor:
            return 'val_total_loss', 'min', None
        best = cb.best_model_score
        return cb.monitor, cb.mode, (None if best is None else float(best))

    def _accumulate_val(self, values: Dict, batch_size: int):
        for key, value in values.items():
            if key == 'epoch_exact':
                continue
            self._val_sums[key] = self._val_sums.get(key, 0.0) + float(value) * batch_size
            self._val_counts[key] = self._val_counts.get(key, 0) + batch_size

    def on_validation_epoch_end(self):
        """Print this validation run's means to stdout and append them to ``val_metrics_file``.

        Means are batch-size weighted and pooled over ranks. Keys can differ between
        ranks (e.g. negative stats), so the key set is gathered first.
        """
        keys = set(self._val_sums)
        distributed = torch.distributed.is_available() and torch.distributed.is_initialized() \
            and torch.distributed.get_world_size() > 1
        if distributed:
            gathered = [None] * torch.distributed.get_world_size()
            torch.distributed.all_gather_object(gathered, sorted(keys))
            keys = set().union(*gathered)
        keys = sorted(keys)
        packed = torch.tensor(
            [self._val_sums.get(k, 0.0) for k in keys] + [float(self._val_counts.get(k, 0)) for k in keys],
            dtype=torch.float64, device=self.device,
        )
        if distributed:
            torch.distributed.all_reduce(packed)
        self._pending_prints = []
        if self.trainer.sanity_checking:
            return
        self._sample_and_score()
        if not self.trainer.is_global_zero or not keys:
            return
        n = len(keys)
        means = {k: (packed[i] / packed[n + i].clamp(min=1)).item() for i, k in enumerate(keys)}

        shown = [('total', 'val_total_loss'), ('fm', 'val_fm_loss'), ('energy', 'val_energy_loss'),
                 ('loss_net', 'val_loss_net')]
        shown += [(feat, f'{feat}_val_loss') for feat in self.canonical_feat_order]
        summary = ' | '.join(f'{name} {means[key]:.4f}' for name, key in shown if key in means)

        # Same rule as the checkpoint callback, which updates best.ckpt right after this hook.
        monitor, mode, best = self._checkpoint_monitor()
        value = means.get(monitor)
        is_best = value is not None and (
            best is None or (value < best if mode == 'min' else value > best))
        mark = f'  <- best {monitor}' if is_best else ''
        self._pending_prints.insert(0, f'[val] epoch {self.current_epoch}: {summary}{mark}')
        row = {'epoch': self.current_epoch, 'step': self.global_step, 'best': int(is_best), **means}
        self._append_csv(getattr(self, 'val_metrics_file', None), row)

    def on_validation_end(self):
        # Printed after the progress bar has closed the validation bar, so the lines are not
        # interleaved with bar redraws in Slurm logs.
        if self.trainer.is_global_zero:
            for line in getattr(self, '_pending_prints', []):
                print(line, flush=True)
        self._pending_prints = []

    @staticmethod
    def _append_csv(path, row: Dict):
        """Append one row; the header is fixed by the first row written to the file."""
        if path is None:
            return
        path = Path(path)
        if path.exists():
            with open(path, newline='') as f:
                fields = next(csv.reader(f))
        else:
            fields = list(row)
        with open(path, 'a', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
            if f.tell() == 0:
                writer.writeheader()
            writer.writerow(row)

    def _sample_and_score(self):
        """Sample molecules after validation and log their quality (validity, stability, PoseBusters).

        Runs when sample_interval epochs have passed since the last round; sample_interval <= 0 or
        n_mols_to_sample == 0 turns it off. n_mols_to_sample is the total across ranks
        (e.g. 100 -> 25 on each of 4 GPUs); every rank runs this together.
        """
        if self.sample_interval <= 0 or self.n_mols_to_sample <= 0:
            return
        progress = self.current_epoch + 1 if not hasattr(self, 'batches_per_epoch') \
            else self.last_epoch_exact + 1 / self.batches_per_epoch
        if progress - self.last_sample_marker < self.sample_interval - 1e-6:
            return
        self.last_sample_marker = progress
        world_size = max(int(self.trainer.world_size), 1)
        rank = int(self.trainer.global_rank)
        base, rem = divmod(int(self.n_mols_to_sample), world_size)
        n_local = base + (1 if rank < rem else 0)
        if n_local == 0:
            raise RuntimeError(
                f'n_mols_to_sample={self.n_mols_to_sample} is smaller than world_size={world_size}'
            )
        sampled_molecules = self.sample_random_sizes(n_molecules=n_local, device=self.device)
        metrics = self.sample_analyzer.analyze(
            sampled_molecules,
            energy_div=False,
            functional_validity=self.sample_functional_validity,
            posebusters=True,
        )
        metrics = {key: float(value) for key, value in metrics.items()}
        # Counts match across ranks, so the cross-rank mean is the mean over all molecules.
        self.log_dict(metrics, sync_dist=world_size > 1)
        if world_size > 1 and torch.distributed.is_initialized():
            keys = sorted(metrics)
            packed = torch.tensor([metrics[k] for k in keys], dtype=torch.float64, device=self.device)
            torch.distributed.all_reduce(packed)
            metrics = {k: (packed[i] / world_size).item() for i, k in enumerate(keys)}
        if not self.trainer.is_global_zero:
            return
        shown = [('valid', 'frac_valid_mols'), ('connected', 'frac_connected'),
                 ('stable_atom', 'frac_atoms_stable'), ('stable_mol', 'frac_mols_stable_valence'),
                 ('pb_valid', 'pb_valid')]
        summary = ' | '.join(f'{name} {metrics[key]:.3f}' for name, key in shown if key in metrics)
        self._pending_prints.append(f'[sample] epoch {self.current_epoch} ({self.n_mols_to_sample} mols): {summary}')
        sample_file = getattr(self, 'val_metrics_file', None)
        if sample_file is not None:
            self._append_csv(Path(sample_file).with_name('sample_metrics.csv'),
                             {'epoch': self.current_epoch, 'step': self.global_step, **metrics})

    @torch.no_grad()
    def _maybe_probe_confidence(self, pred: LossNetInput, node_batch_idx: torch.Tensor, geom_index):
        """Update per-head confidence from candidate ranking on this val batch.

        Candidates (prediction, gold coordinates, negatives) share the prediction's
        categories and noisy state, so they differ only in geometry. Counts are summed
        over ranks so every rank derives the same head weights.
        """
        epoch = int(self.current_epoch)
        conf = self.head_conf
        if not (conf.should_measure(epoch) or conf.is_active(epoch)):
            return

        g = pred.g
        x_gt = g.ndata['x_1_true']
        batch_num_nodes = g.batch_num_nodes()
        real_mask = self._real_mask(pred)
        pad_mask = None if real_mask is None else ~real_mask

        stats = {}
        if conf.should_measure(epoch):
            was_training = self.loss_net.training
            self.loss_net.eval()
            x_hat = pred.candidate['x'].detach()

            candidates = [x_hat, x_gt]
            if self.negative_cfg.active:
                def energy_fn(positions):
                    return self._seal_reward(self.loss_net(pred.with_positions(positions)))
                neg, _ = sample_negatives(
                    self.negative_cfg, x_hat, x_gt, node_batch_idx, batch_num_nodes,
                    fake_mask=pad_mask, energy_fn=energy_fn,
                )
                candidates.extend(neg[i] for i in range(neg.shape[0]))

            energies, violations = [], []
            for pose in candidates:
                energies.append(self.loss_net(pred.with_positions(pose)))
                violations.append(multihead_raw_margins(
                    pose, x_gt, node_batch_idx, batch_num_nodes, geom_index,
                    self.seal_head_order, self.seal_dihedral_sin_threshold,
                    node_mask=real_mask,
                ))
            self.loss_net.train(was_training)

            e = torch.stack(energies, dim=1)     # (B, C, H)
            v = torch.stack(violations, dim=1)   # (B, C, H)
            correct, valid = ranking_accuracy(e, v, tie_tol=conf.cfg.tie_tol)
            correct, valid = all_reduce_counts(correct, valid)
            stats = conf.update_from_counts(correct, valid, epoch)

        # Apply confidence weights only after warmup. Probe may still run earlier
        # so the EMA is warm when is_active becomes true.
        if conf.is_active(epoch):
            self._pose_head_weights = list(conf.pose_weights(self.multihead_pose_prior))
            self.multihead_loss_fn.head_loss_weights = tuple(
                conf.loss_weights(self.multihead_loss_prior)
            )
        log_dict = {f'conf_{k}': v for k, v in stats.items()}
        for i, name in enumerate(self.seal_head_order):
            log_dict[f'conf_pose_w_{name}'] = self._pose_head_weights[i]
            log_dict[f'conf_loss_w_{name}'] = self.multihead_loss_fn.head_loss_weights[i]
        self.log_dict(log_dict, batch_size=g.batch_size, sync_dist=True)
    
    def forward(self, g: dgl.DGLGraph):
        losses, _, _, _ = self._forward_pass(g)
        return losses

    def _forward_pass(self, g: dgl.DGLGraph):
        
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

        # the loss-net is conditioned on exactly what the vector field sees
        condition = noisy_state(g, t) if self.seal_enabled else None

        # forward pass for the vector field
        vf_output = self.vector_field(g, t, node_batch_idx=node_batch_idx, upper_edge_mask=upper_edge_mask)

        # get the target (label) for each feature
        targets = {}
        alpha_t_prime = self.interpolant_scheduler.alpha_t_prime(t)
        for feat_idx, feat in enumerate(self.canonical_feat_order):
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

        return losses, vf_output, node_batch_idx, condition
    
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

        # get the number of atoms that will be in each molecules
        atoms_per_molecule = self.sample_n_atoms(n_molecules).to(device)

        return self.sample(atoms_per_molecule, 
            device=device,  
            stochasticity=stochasticity, 
            high_confidence_threshold=high_confidence_threshold,
            xt_traj=xt_traj,
            ep_traj=ep_traj, **kwargs)
    

    @torch.no_grad()
    def sample(self, n_atoms: torch.Tensor, n_timesteps: int = None, device="cuda:0",
        stochasticity=None, high_confidence_threshold=None, xt_traj=False, ep_traj=False, 
        prior=None,
        **kwargs):
        """Sample molecules with the given number of atoms.
        
        Args:
            n_atoms (torch.Tensor): Tensor of shape (batch_size,) containing the number of atoms in each molecule.
        """
        if n_timesteps is None:
            n_timesteps = self.default_n_timesteps

        if xt_traj or ep_traj:
            visualize = True
        else:
            visualize = False

        batch_size = n_atoms.shape[0]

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
