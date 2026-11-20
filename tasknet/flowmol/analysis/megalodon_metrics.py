"""Megalodon's QM9 benchmark metrics (Megalodon paper, Table 7) for SampledMolecule lists.

  2D topological (higher is better):
    atom_stable_std / mol_stable_std  valence check with the standard EDM / MiDi table (FlowMol's own
                                      frac_atoms_stable / frac_mols_stable_valence use the training-data table)
    valid_connected                   one fragment and RDKit-sanitizable (FlowMol's frac_valid_mols
                                      only requires the largest fragment to sanitize)
  3D distributional (lower is better): bond_length_w1, bond_angle_w1, dihedral_w1
    weighted Wasserstein distances to the reference geometry of the test split
    (bond lengths by bond type, angles by central atom, torsions by central bond; valid molecules only).
    Megalodon's paper uses the train split as reference; here it is the held-out test split.

The computation is Megalodon's own code (tasknet/megalodon/src/megalodon/metrics); only the
conversion from FlowMol's SampledMolecule to Megalodon's Molecule lives here. The reference file
is built by evaluation/build_geometry_stats.py.
"""
import math
import pickle
import sys
from pathlib import Path
from types import SimpleNamespace
import torch
import torchmetrics

_MEGALODON_SRC = Path(__file__).resolve().parents[2] / 'megalodon' / 'src'
if str(_MEGALODON_SRC) not in sys.path:
    sys.path.insert(0, str(_MEGALODON_SRC))

from megalodon.metrics.geometry import compute_bond_angles, compute_bond_lengths, compute_torsion_angles  # noqa: E402
from megalodon.metrics.molecule import Molecule  # noqa: E402
from megalodon.metrics.molecule_metrics_3d import Molecule3DMetrics, collect_geometry  # noqa: E402
from megalodon.metrics.molecule_stability_2d import Molecule2DStability  # noqa: E402

GEOMETRY_STATS_FILE = 'test_geometry_stats.pkl'


def _local_only(metric_obj):
    """Megalodon keeps its scores in torchmetrics MeanMetrics, whose compute() all-gathers across
    DDP ranks. These scores are per rank (CPU tensors, which NCCL cannot gather), so switch that off."""
    for value in vars(metric_obj).values():
        if isinstance(value, torchmetrics.Metric):
            value.sync_on_compute = False
            value._to_sync = False
    return metric_obj


def to_megalodon(mol) -> Molecule:
    """SampledMolecule (fake atoms already removed) -> Megalodon Molecule."""
    atom_map = list(mol.atom_type_map)
    n = mol.positions.shape[0]
    atom_types = torch.tensor([atom_map.index(a) for a in mol.atom_types], dtype=torch.long)
    bonds = torch.zeros(n, n, dtype=torch.long)
    src, dst, kind = mol.bond_src_idxs.long(), mol.bond_dst_idxs.long(), mol.bond_types.long()
    bonds[src, dst] = kind
    bonds[dst, src] = kind
    charges = mol.atom_charges if mol.atom_charges is not None else torch.zeros(n, dtype=torch.long)
    return Molecule(atom_types, bonds, mol.positions.cpu(), {'atom_decoder': atom_map}, charges=charges.cpu())


def reference_geometry(rdkit_mols) -> dict:
    """Reference distributions in Megalodon's format (same filtering as for generated molecules)."""
    return {
        'bond_lengths': collect_geometry(rdkit_mols, compute_bond_lengths, preserve_aromatic=False),
        'bond_angles': collect_geometry(rdkit_mols, compute_bond_angles, preserve_aromatic=False),
        'dihedrals': collect_geometry(rdkit_mols, compute_torsion_angles, preserve_aromatic=False),
    }


class MegalodonMetrics:

    def __init__(self, processed_data_dir: Path, geometry: bool = True):
        # geometry=False: 2D metrics only, without loading the reference file (GBs for GEOM).
        stats_file = Path(processed_data_dir) / GEOMETRY_STATS_FILE
        self.statistics = None
        if geometry and stats_file.exists():
            with open(stats_file, 'rb') as f:
                self.statistics = SimpleNamespace(**pickle.load(f))

    def __call__(self, sampled_molecules) -> dict:
        mols = [to_megalodon(m) for m in sampled_molecules]
        atom_map = list(sampled_molecules[0].atom_type_map)
        stab, _, valid_molecules, _ = _local_only(Molecule2DStability({'atom_decoder': atom_map}))(mols)
        out = {'atom_stable_std': stab['atm_stable'], 'mol_stable_std': stab['mol_stable'],
               'valid_connected': stab['validity']}
        if self.statistics is None:
            return out
        if valid_molecules:
            w1 = _local_only(Molecule3DMetrics({'statistics': self.statistics}, preserve_aromatic=False))(
                [m.rdkit_mol for m in mols])
        else:  # no valid molecule: Megalodon's code would return 0 (= perfect)
            w1 = {'bond_lengths': math.nan, 'bond_angles': math.nan, 'dihedrals': math.nan}
        out.update(bond_length_w1=w1['bond_lengths'], bond_angle_w1=w1['bond_angles'],
                   dihedral_w1=w1['dihedrals'])
        return out
