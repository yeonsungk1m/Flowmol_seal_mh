"""Convert trusted local .smol splits without resplitting, filtering or coordinate scaling."""
import argparse
import hashlib
import json
import pickle
from pathlib import Path
import torch
from rdkit import Chem
from tqdm import tqdm

ATOM_MAP = ["C", "H", "N", "O", "F"]
NUMBERS = [6, 1, 7, 8, 9]


def convert_molecule(obj):
    xyz = torch.as_tensor(obj["coords"]).float()
    z = torch.as_tensor(obj["atomics"]).long()
    charges = torch.as_tensor(obj["charges"]).long()
    if z.ndim != 1 or not torch.isfinite(xyz).all():
        raise ValueError("Expected atomic numbers and finite Angstrom coordinates")
    if not ((charges >= -2) & (charges <= 3)).all():
        raise ValueError("Charge outside FlowMol's [-2,3] encoding")
    if obj.get("bond_types") is not None:
        idx, kind = torch.as_tensor(obj["bond_indices"]).long(), torch.as_tensor(obj["bond_types"]).long()
    else:
        edges = torch.as_tensor(obj["bonds"]).long()
        idx, kind = edges[:, :2], edges[:, 2]
    # Canonicalise duplicate directed edges while validating labels.
    edges = {}
    for (i, j), k in zip(idx.tolist(), kind.tolist()):
        if k == 0:
            continue
        if not (0 <= i < len(z) and 0 <= j < len(z)) or i == j or k not in (1, 2, 3, 4):
            raise ValueError("Invalid bond index or type")
        pair = tuple(sorted((i, j)))
        if pair in edges and edges[pair] != k:
            raise ValueError("Conflicting bond labels")
        edges[pair] = k
    if 4 in edges.values():
        mol = Chem.RWMol()
        for atomic, charge in zip(z.tolist(), charges.tolist()):
            atom = Chem.Atom(atomic)
            atom.SetFormalCharge(charge)
            mol.AddAtom(atom)
        kinds = [None, Chem.BondType.SINGLE, Chem.BondType.DOUBLE, Chem.BondType.TRIPLE, Chem.BondType.AROMATIC]
        for (i, j), kind in edges.items():
            mol.AddBond(i, j, kinds[kind])
            if kind == 4:
                mol.GetAtomWithIdx(i).SetIsAromatic(True)
                mol.GetAtomWithIdx(j).SetIsAromatic(True)
        mol = mol.GetMol()
        # .smol stores atomic number/charge but not bracket-H or radical
        # metadata. Recover those from its own SMILES only when the complete
        # labelled graph matches, without adding/removing/reordering atoms.
        params = Chem.SmilesParserParams()
        params.removeHs = False
        template = Chem.MolFromSmiles(obj["id"], params)
        if template is not None and template.GetNumAtoms() == len(z):
            mapping = template.GetSubstructMatch(mol)
            if len(mapping) == len(z) and template.GetNumBonds() == len(edges):
                for i, j in enumerate(mapping):
                    source_atom = template.GetAtomWithIdx(j)
                    mol.GetAtomWithIdx(i).SetNumExplicitHs(source_atom.GetNumExplicitHs())
                    mol.GetAtomWithIdx(i).SetNumRadicalElectrons(source_atom.GetNumRadicalElectrons())
        Chem.SanitizeMol(mol)
        Chem.Kekulize(mol, clearAromaticFlags=True)
        edges = {tuple(sorted((b.GetBeginAtomIdx(), b.GetEndAtomIdx()))): int(b.GetBondTypeAsDouble())
                 for b in mol.GetBonds()}
    ids = torch.tensor([NUMBERS.index(a) for a in z.tolist()])
    pairs = sorted(edges)
    idx = torch.tensor(pairs, dtype=torch.int32).reshape(-1, 2)
    kind = torch.tensor([edges[p] for p in pairs], dtype=torch.int64)
    if len(kind) and not ((kind >= 1) & (kind <= 3)).all():
        raise ValueError("Kekulization did not produce single/double/triple bonds")
    return xyz, torch.nn.functional.one_hot(ids, 5).float(), charges.int(), idx, kind


def write_valencies(data, output):
    """Valencies seen in the training data, for FlowMol's SampleAnalyzer stability check.

    Same file as process_geom.py writes for GEOM: {atom: {charge: [bond-order sums]}},
    kekulized (integer bond orders), named so explicit_aromaticity is read as off.
    """
    bond_counts = data["edge_idx_array"].diff(dim=1).flatten().long()
    mol_of_bond = torch.repeat_interleave(torch.arange(len(bond_counts)), bond_counts)
    offset = data["node_idx_array"][:, 0].long()[mol_of_bond]
    src = data["bond_idxs"][:, 0].long() + offset
    dst = data["bond_idxs"][:, 1].long() + offset
    order = data["bond_types"].long()
    valence = torch.zeros(len(data["atom_types"]), dtype=torch.long)
    valence.index_add_(0, src, order).index_add_(0, dst, order)
    rows = torch.stack([data["atom_types"].argmax(-1), data["atom_charges"].long(), valence], dim=1)
    table = {}
    for atom, charge, value in torch.unique(rows, dim=0).tolist():
        table.setdefault(ATOM_MAP[atom], {}).setdefault(charge, []).append(value)
    path = output / "train_data_valencies_kekulized.json"
    path.write_text(json.dumps(table))
    return path


def convert_split(source, output, limit=None):
    raw = source.read_bytes()
    records = pickle.loads(raw)
    if limit is not None:
        records = records[:limit]
    positions, atoms, charges, indices, kinds, smiles, nodes, edges = [], [], [], [], [], [], [], []
    na = ne = 0
    marginal_edges = torch.zeros(4, dtype=torch.long)
    for index, record in enumerate(tqdm(records, desc=source.stem)):
        try:
            obj = pickle.loads(record)
            xyz, a, c, ix, k = convert_molecule(obj)
        except Exception as exc:
            raise ValueError(f"{source}, molecule {index}: {exc}") from exc
        positions.append(xyz); atoms.append(a); charges.append(c); indices.append(ix); kinds.append(k)
        smiles.append(obj["id"])
        nodes.append([na, na + len(xyz)]); edges.append([ne, ne + len(k)])
        na += len(xyz); ne += len(k)
        marginal_edges += torch.bincount(k, minlength=4)
        marginal_edges[0] += len(xyz) * (len(xyz)-1)//2 - len(k)
    data = dict(positions=torch.cat(positions), atom_types=torch.cat(atoms),
                atom_charges=torch.cat(charges), bond_types=torch.cat(kinds), bond_idxs=torch.cat(indices),
                node_idx_array=torch.tensor(nodes, dtype=torch.int32),
                edge_idx_array=torch.tensor(edges, dtype=torch.int32), smiles=smiles)
    name = source.stem
    torch.save(data, output / f"{name}_data_processed.pt")
    if name == "train":
        sizes = data["node_idx_array"].diff(dim=1).flatten()
        torch.save(torch.unique(sizes, return_counts=True), output / "train_data_n_atoms_histogram.pt")
        atom_ids = data["atom_types"].argmax(-1)
        charge_ids = data["atom_charges"].long() + 2
        pa = torch.bincount(atom_ids, minlength=5).float(); pa /= pa.sum()
        pc = torch.bincount(charge_ids, minlength=6).float(); pc /= pc.sum()
        pe = marginal_edges.float(); pe /= pe.sum()
        joint = torch.bincount(atom_ids * 6 + charge_ids, minlength=30).reshape(5, 6).float()
        conditional = joint / joint.sum(-1, keepdim=True).clamp_min(1)
        torch.save((pa, pc, pe, conditional), output / "train_data_marginal_dists.pt")
        write_valencies(data, output)
    return {"source": str(source.resolve()), "sha256": hashlib.sha256(raw).hexdigest(),
            "molecules": len(records), "atoms": na, "bonds": ne}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input", default="/data/bioai/qm9/smol")
    p.add_argument("--output", default=str(Path(__file__).resolve().parents[1] / "data/flowmol_qm9"))
    p.add_argument("--limit", type=int, help="Smoke data only; use a separate output directory")
    p.add_argument("--valencies-only", action="store_true",
                   help="Only (re)write train_data_valencies_kekulized.json from an existing train_data_processed.pt")
    args = p.parse_args()
    output = Path(args.output)
    if args.valencies_only:
        data = torch.load(output / "train_data_processed.pt", weights_only=False)
        print(f"Wrote {write_valencies(data, output)}")
        return
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Refusing to overwrite nonempty directory: {output}")
    output.mkdir(parents=True, exist_ok=True)
    manifest = {"version": 1, "units": "angstrom", "atom_map": ATOM_MAP,
                "smoke_limit": args.limit, "splits": {}}
    for split in ("train", "val", "test"):
        manifest["splits"][split] = convert_split(Path(args.input) / f"{split}.smol", output, args.limit)
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
