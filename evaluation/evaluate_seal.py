"""Generate once from last.ckpt, save raw geometries, then compute offline metrics."""
import argparse
import hashlib
import json
from pathlib import Path
import torch
from rdkit import Chem
from tqdm import tqdm
from flowmol.models.flowmol import FlowMol

# Same QM9 valence rules as the existing SemlaFlow evaluation.
VALENCE = {"H": {0: [1], 1: [0], -1: [0]}, "C": {0: [3, 4], 1: [3], -1: [3]},
           "N": {0: [2, 3], 1: [2, 3, 4], -1: [2]}, "O": {0: [2], 1: [3], -1: [1]},
           "F": {0: [1], -1: [0]}}


def geometry(record, stats):
    xyz, symbols, bonds = record["coords"], record["atoms"], record["bonds"]
    n = len(symbols)
    z = [Chem.GetPeriodicTable().GetAtomicNumber(a) for a in symbols]
    adj = torch.zeros(n, n, dtype=torch.bool)
    kinds = torch.zeros(n, n, dtype=torch.long)
    for i, j, k in bonds:
        adj[i, j] = adj[j, i] = True
        kinds[i, j] = kinds[j, i] = k
    two = (adj.float() @ adj.float()) > 0
    three = (two.float() @ adj.float()) > 0
    cc = torch.triu(~(adj | two | three), diagonal=1)
    dist = torch.cdist(xyz, xyz)
    result = []
    for mode in ("bond", "clash"):
        candidates = torch.triu(adj, diagonal=1) if mode == "bond" else cc
        errors = []
        for i, j in candidates.nonzero().tolist():
            a, b = sorted((z[i], z[j]))
            key = f"{a}:{b}:{int(kinds[i,j])}" if mode == "bond" else f"{a}:{b}"
            entry = stats[mode].get(key)
            if entry is None:
                continue
            r = float(dist[i, j])
            errors.append(max(entry["lower"] - r, 0) + max(r - entry["upper"], 0)
                          if mode == "bond" else max(entry["value"] - r, 0))
        count = int(candidates.sum())
        result.append({"violation": sum(errors)/len(errors) if errors else None,
                       "violating_pairs": sum(e > 0 for e in errors), "supported_pairs": len(errors),
                       "coverage": len(errors)/count if count else None})
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--stats", required=True, help="Fixed train distribution stats for offline evaluation only")
    p.add_argument("--count", type=int, default=5000)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--seed", type=int, default=12345)
    p.add_argument("--steps", type=int, default=250)
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    if args.count <= 0 or args.batch_size <= 0:
        raise ValueError("count and batch-size must be positive")
    if Path(args.checkpoint).name != "last.ckpt":
        raise ValueError("This experiment evaluates last.ckpt only")
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    if (output / "samples.pt").exists():
        raise FileExistsError("samples.pt already exists; choose a new evaluation directory")
    torch.manual_seed(args.seed)
    stats = torch.load(args.stats, map_location="cpu", weights_only=False)
    model = FlowMol.load_from_checkpoint(args.checkpoint, map_location="cpu",
                                         sample_interval=0).to(args.device).eval()
    records, generated, valid_smiles, connected, stable = [], [], [], 0, 0
    with torch.no_grad(), tqdm(total=args.count, desc="Generate") as progress:
        while len(records) < args.count:
            samples = model.sample_random_sizes(min(args.batch_size, args.count-len(records)),
                                               device=args.device, n_timesteps=args.steps)
            for mol in samples:
                record = {"coords": mol.positions.detach().cpu(), "atoms": mol.atom_types,
                          "charges": mol.atom_charges.detach().cpu(),
                          "bonds": list(zip(mol.bond_src_idxs.tolist(), mol.bond_dst_idxs.tolist(), mol.bond_types.tolist()))}
                records.append(record)
                # Retain only CPU analysis inputs, not DGL graphs/GPU tensors.
                generated.append((mol.rdkit_mol, mol.valencies.detach().cpu()))
            progress.update(len(samples))
    # Preserve generated graph/coordinates before any geometry analysis or optimization.
    torch.save(records, output / "samples.pt")
    for record, (rdmol, valencies) in tqdm(zip(records, generated), total=len(records), desc="Chemical metrics"):
        stable += int(len(record["atoms"]) > 0 and all(
            int(v) in VALENCE.get(a, {}).get(int(c), [])
            for a, c, v in zip(record["atoms"], record["charges"], valencies)))
        try:
            rd = Chem.Mol(rdmol)
            Chem.SanitizeMol(rd)
            if not rd.GetNumAtoms():
                continue
            valid_smiles.append(Chem.MolToSmiles(Chem.RemoveHs(rd), canonical=True))
            connected += int(len(Chem.GetMolFrags(rd)) == 1)
        except Exception:
            pass
    report = {"count": len(records), "seed": args.seed, "checkpoint": str(Path(args.checkpoint).resolve()),
              "stats_sha256": hashlib.sha256(Path(args.stats).read_bytes()).hexdigest(),
              "validity": len(valid_smiles)/len(records), "connected-validity": connected/len(records),
              "uniqueness": len(set(valid_smiles))/len(valid_smiles) if valid_smiles else None,
              "molecule-stability": stable/len(records)}
    rows = [geometry(r, stats) for r in tqdm(records, desc="Geometry metrics")]
    for idx, name in enumerate(("bond-length", "steric-clash")):
        values = [r[idx] for r in rows]
        eligible = [r for r in values if r["violation"] is not None]
        coverage = [r["coverage"] for r in values if r["coverage"] is not None]
        supported = sum(r["supported_pairs"] for r in values)
        report[name+"-violation"] = sum(r["violation"] for r in eligible)/len(eligible) if eligible else None
        report[name+"-violation-rate"] = sum(r["violating_pairs"] for r in values)/supported if supported else None
        report[name+"-violating-molecule-rate"] = sum(r["violating_pairs"] > 0 for r in eligible)/len(eligible) if eligible else None
        report[name+"-coverage"] = sum(coverage)/len(coverage) if coverage else None
        report[name+"-unevaluable"] = len(values)-len(eligible)
    (output / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
