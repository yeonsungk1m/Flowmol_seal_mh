"""Checks for the conditional graph list, atom alignment, and same-bin filter."""

from __future__ import annotations

import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path

import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem

HERE = Path(__file__).resolve().parents[1]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from common import assert_expected_counts, resolve, runnable_rows  # noqa: E402
from gold import align_conformers  # noqa: E402
from rmsd_bins import bin_comparison, width_edges  # noqa: E402


BOND_CODE = {
    Chem.BondType.SINGLE: 1,
    Chem.BondType.DOUBLE: 2,
    Chem.BondType.TRIPLE: 3,
    Chem.BondType.AROMATIC: 4,
}


def _spec(molecule):
    symbols = [atom.GetSymbol() for atom in molecule.GetAtoms()]
    charges = [int(atom.GetFormalCharge()) for atom in molecule.GetAtoms()]
    bond_idxs = []
    bond_types = []
    for bond in molecule.GetBonds():
        bond_idxs.append((bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()))
        bond_types.append(BOND_CODE[bond.GetBondType()])
    coords = []
    for conformer in molecule.GetConformers():
        positions = np.zeros((molecule.GetNumAtoms(), 3), dtype=np.float64)
        for index in range(molecule.GetNumAtoms()):
            point = conformer.GetAtomPosition(index)
            positions[index] = (point.x, point.y, point.z)
        coords.append(positions)
    return symbols, charges, bond_idxs, bond_types, np.stack(coords, axis=0)


def _permute(molecule, perm: np.ndarray):
    inverse = np.empty(perm.shape[0], dtype=np.int64)
    inverse[perm] = np.arange(perm.shape[0])
    permuted = Chem.RWMol()
    for old in perm.tolist():
        atom = molecule.GetAtomWithIdx(int(old))
        fresh = Chem.Atom(atom.GetAtomicNum())
        fresh.SetFormalCharge(atom.GetFormalCharge())
        fresh.SetNoImplicit(True)
        permuted.AddAtom(fresh)
    for bond in molecule.GetBonds():
        begin = int(inverse[bond.GetBeginAtomIdx()])
        end = int(inverse[bond.GetEndAtomIdx()])
        permuted.AddBond(begin, end, bond.GetBondType())
    built = permuted.GetMol()
    for conformer in molecule.GetConformers():
        copied = Chem.Conformer(molecule.GetNumAtoms())
        for new_index, old_index in enumerate(perm.tolist()):
            copied.SetAtomPosition(new_index, conformer.GetAtomPosition(int(old_index)))
        built.AddConformer(copied, assignId=True)
    return built, inverse


class ConditionalEvaluationTest(unittest.TestCase):
    def test_graph_list_counts(self):
        rows = runnable_rows(resolve("evaluation/conditional_conformer/conditional_generation.csv"))
        counts = assert_expected_counts(rows)
        self.assertEqual(counts["molecules"], 188)
        self.assertEqual(counts["generated"], 19629 * 2)

    def test_alignment_undoes_atom_permutation(self):
        molecule = Chem.AddHs(Chem.MolFromSmiles("NC(O)F"))
        conformer_ids = AllChem.EmbedMultipleConfs(molecule, numConfs=3, randomSeed=2)
        self.assertEqual(len(list(conformer_ids)), 3)
        symbols, charges, bond_idxs, bond_types, original = _spec(molecule)
        perm = np.array([4, 0, 6, 1, 5, 2, 3, 7], dtype=np.int64)
        self.assertEqual(set(perm.tolist()), set(range(molecule.GetNumAtoms())))
        permuted, inverse = _permute(molecule, perm)
        aligned, source = align_conformers(symbols, charges, bond_idxs, bond_types, permuted)
        identity = Counter(zip(symbols, charges))
        unique = [index for index, key in enumerate(zip(symbols, charges)) if identity[key] == 1]
        self.assertTrue(unique)
        self.assertTrue(np.allclose(aligned[:, unique, :], original[:, unique, :], atol=1e-6))
        self.assertTrue(np.array_equal(source[unique], inverse[unique]))

    def test_width_edges_stop_at_max_rmsd(self):
        self.assertEqual(width_edges(1.0, 4.0), [(0.0, 1.0), (1.0, 2.0), (2.0, 3.0), (3.0, 4.0)])
        self.assertEqual(width_edges(0.5, 4.0)[-1], (3.5, 4.0))
        self.assertEqual(width_edges(0.3, 4.0)[0], (0.0, 0.3))
        self.assertEqual(width_edges(0.3, 4.0)[-1], (3.9, 4.0))

    def test_same_sample_keeps_only_shared_bin(self):
        def row(molecule_id, conformer_id, rmsd):
            return {
                "molecule_id": molecule_id,
                "conformer_id": conformer_id,
                "min_rmsd": rmsd,
                "bond_length_mae": rmsd / 10.0,
                "bond_angle_mae": rmsd,
                "torsion_error": rmsd,
                "steric_clash_rate": 0.0,
            }

        reference = [row(1, 0, 0.20), row(1, 1, 0.20), row(1, 2, 4.20)]
        other = [row(1, 0, 0.25), row(1, 1, 0.50), row(1, 2, 4.30)]
        result = bin_comparison(reference, other, "baseline", "seal", 0.3, 4.0, 1.96, 5)
        self.assertEqual(result["n_pairs"], 3)
        self.assertEqual(result["n_kept"], 1)
        self.assertEqual(result["kept"][0]["conformer_id"], 0)
        reasons = {row["reason"] for row in result["excluded"]}
        self.assertIn("different RMSD bin", reasons)
        self.assertIn("above max RMSD", reasons)
        with tempfile.TemporaryDirectory() as directory:
            from rmsd_bins import plot_width

            plot_width(
                result,
                Path(directory) / "bins.png",
                "Baseline",
                "SEAL-3DS",
                {"color": "#d62728", "marker": "o"},
                {"color": "#1f77b4", "marker": "s"},
                {"dpi": 80, "annotate_small_bins": True},
            )
            self.assertTrue((Path(directory) / "bins.png").is_file())


if __name__ == "__main__":
    unittest.main()
