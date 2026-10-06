"""Last-checkpoint evaluation: paper metrics plus explicit geometry constraints."""
import argparse
import hashlib
import importlib.metadata
import json
import shutil
import subprocess
import sys
from pathlib import Path
import numpy as np
import torch
import yaml
from rdkit import Chem
from tqdm import tqdm
from export_results import export_report
from paper_metrics import (ROOT, digest, load_rules, reference, make_mol, fg_counts,
                           angle_metric, relax, summarize_geometry, validity)


def dataset_records(path, count, seed):
    """Random molecules of a processed split in the same record format as generated samples."""
    data = torch.load(path, map_location="cpu", weights_only=False)
    symbols = ["C", "H", "N", "O", "F"]
    nodes, edges = data["node_idx_array"].tolist(), data["edge_idx_array"].tolist()
    if count > len(nodes):
        raise ValueError(f"Requested {count} molecules but the split has {len(nodes)}")
    records = []
    for i in np.random.default_rng(seed).choice(len(nodes), count, replace=False).tolist():
        (lo, hi), (el, eh) = nodes[i], edges[i]
        records.append({"coords": data["positions"][lo:hi].float(),
                        "atoms": [symbols[j] for j in data["atom_types"][lo:hi].argmax(-1).tolist()],
                        "charges": data["atom_charges"][lo:hi].long(),
                        "bonds": [(a, b, int(k)) for (a, b), k in
                                  zip(data["bond_idxs"][el:eh].tolist(), data["bond_types"][el:eh].tolist())],
                        "dataset_index": i})
    return records


def main():
    p = argparse.ArgumentParser()
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--checkpoint", type=Path)
    # Dataset reference: evaluate `count` random molecules of a processed split instead of samples.
    source.add_argument("--dataset", type=Path, help="processed split, e.g. data/flowmol_qm9/train_data_processed.pt")
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--stats", type=Path, default=ROOT/"stats/seal_geometry_stats.pt")
    p.add_argument("--train-data", type=Path, default=ROOT/"data/flowmol_qm9/train_data_processed.pt")
    p.add_argument("--reference-cache", type=Path, default=ROOT/"stats/flowmol_qm9_paper_reference_v2.pt")
    p.add_argument("--count", type=int, default=None,
                   help="molecules to evaluate; default 5000 samples (checkpoint) or the whole split (dataset)")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--seed", type=int, default=12345)
    p.add_argument("--steps", type=int, default=250)
    p.add_argument("--device", default="cuda")
    p.add_argument("--xtb", default="xtb")
    p.add_argument("--xtb-timeout", type=int, default=600)
    p.add_argument("--threads", type=int, default=2)
    args = p.parse_args()
    if args.count is None:
        args.count = (5000 if args.checkpoint is not None else
                      len(torch.load(args.dataset, map_location="cpu", weights_only=False)["node_idx_array"]))
    if args.checkpoint is not None and (args.checkpoint.name != "last.ckpt" or not args.checkpoint.is_file()):
        p.error("--checkpoint must be an existing last.ckpt")
    if args.dataset is not None and not args.dataset.is_file():
        p.error("--dataset must be an existing processed split")
    if min(args.count, args.batch_size, args.steps, args.threads, args.xtb_timeout) < 1:
        p.error("counts, steps, threads and timeout must be positive")
    # Preflight external tools/resources before expensive model sampling.
    executable = shutil.which(args.xtb)
    if executable is None:
        raise RuntimeError("GFN2-xTB executable missing; no MMFF substitution is performed")
    from posebusters import PoseBusters
    from useful_rdkit_utils.ring_systems import RingSystemLookup
    rules = load_rules()
    ring_lookup = RingSystemLookup.default()
    buster = PoseBusters(config="mol", max_workers=0)
    from evaluate_seal import geometry
    stats = torch.load(args.stats, weights_only=False, map_location="cpu")
    if args.checkpoint is not None:
        provenance = {"checkpoint": str(args.checkpoint.resolve()), "checkpoint_sha256": digest(args.checkpoint),
                      "count": args.count, "seed": args.seed, "steps": args.steps, "batch_size": args.batch_size,
                      "device": args.device, "schema": 1}
    else:
        provenance = {"dataset": str(args.dataset.resolve()), "dataset_sha256": digest(args.dataset),
                      "count": args.count, "seed": args.seed, "schema": 1}
    args.output.mkdir(parents=True, exist_ok=True)
    provenance_file = args.output/"sampling_provenance.json"
    samples_file = args.output/"samples.pt"
    if provenance_file.exists():
        if json.loads(provenance_file.read_text()) != provenance:
            raise ValueError("Evaluation directory belongs to different sampling settings/checkpoint")
    elif any(args.output.iterdir()):
        raise ValueError("Use a new output directory; existing untracked results will not be overwritten")
    else:
        provenance_file.write_text(json.dumps(provenance, indent=2))
    if not samples_file.exists() and args.dataset is not None:
        torch.save(dataset_records(args.dataset, args.count, args.seed), samples_file)
    if not samples_file.exists():
        subprocess.run([sys.executable, str(ROOT/"evaluation/evaluate_seal.py"),
                        "--checkpoint", str(args.checkpoint.resolve()), "--output", str(args.output.resolve()),
                        "--stats", str(args.stats.resolve()), "--count", str(args.count),
                        "--seed", str(args.seed), "--steps", str(args.steps),
                        "--batch-size", str(args.batch_size), "--device", args.device], check=True)
    records = torch.load(samples_file, weights_only=False, map_location="cpu")
    if len(records) != args.count:
        raise ValueError("Saved sample count does not match requested count")
    ref = reference(args.reference_cache, args.train_data, rules, ring_lookup)
    names, patterns, maxima, rule_rows = rules
    versions = {name: importlib.metadata.version(name)
                for name in ("torch", "rdkit", "posebusters", "useful-rdkit-utils")}
    (args.output/"posebusters_config.yaml").write_text(yaml.safe_dump(buster.config))
    xtb_banner = subprocess.run([executable, "--version"], capture_output=True, text=True, check=True).stdout
    # Keep only the version line; the full banner broke the CSV into many lines.
    xtb_version = next((line.strip(" *") for line in xtb_banner.splitlines() if "xtb version" in line),
                       xtb_banner.strip().splitlines()[-1])
    per_molecule, constraints = [], []
    analysis_identity = {"version": 2, "samples_sha256": digest(samples_file),
                         "reference_sha256": digest(args.reference_cache), "stats_sha256": digest(args.stats),
                         "versions": versions, "xtb_version": xtb_version,
                         "xtb_timeout": args.xtb_timeout, "threads": args.threads,
                         "pb_config_sha256": digest(args.output/"posebusters_config.yaml"),
                         "chembl_lookup_sha256": hashlib.sha256(
                             json.dumps(sorted((str(k), int(v)) for k, v in ring_lookup.ring_dict.items())).encode()
                         ).hexdigest()}
    analysis_file = args.output/"analysis_provenance.json"
    if analysis_file.exists() and json.loads(analysis_file.read_text()) != analysis_identity:
        raise ValueError("Analysis dependencies/settings changed; choose a fresh evaluation directory")
    analysis_file.write_text(json.dumps(analysis_identity, indent=2))
    rows_dir = args.output/"per_molecule"
    rows_dir.mkdir(exist_ok=True)
    for i, record in enumerate(tqdm(records, desc="PB / FG / rings / GFN2-xTB")):
        row_path = rows_dir/f"{i:05d}.json"
        if row_path.exists():
            saved = json.loads(row_path.read_text())
            per_molecule.append(saved["paper"])
            constraints.append(saved["constraints"])
            continue
        row = {"index": i, "valid": False, "valid_full": False, "pb_valid": False, "pb_nan_checks": 0,
               "fg_instances": None, "fg_flags": None, "ood_rings": None,
               "delta_energy_kcal_mol": None, "rmsd_angstrom": None,
               "relax_eligible": False, "relax_error": None, "pb_error": None}
        mol = None
        try:
            mol = make_mol(record)
        except Exception as exc:
            row["build_error"] = str(exc)
        if mol is not None and mol.GetNumAtoms():
            # Official FlowMol code reports largest-component validity.
            row["valid"], clean = validity(mol)
            row["valid_full"] = clean is not None
            try:
                frame = buster.bust([Chem.Mol(mol)], None, None)
                if len(frame) != 1 or "sanitization" not in frame:
                    raise ValueError("Unexpected PoseBusters result shape/schema")
                tests = frame.iloc[0]
                row["pb_checks"] = {str(k): None if v is None or v != v else bool(v) for k, v in tests.items()}
                row["pb_nan_checks"] = sum(v is None for v in row["pb_checks"].values())
                # Official SampleAnalyzer: sanitization passed and every column truthy
                # via ndarray.astype(bool), so a NaN (not-run) check counts as passed.
                row["pb_valid"] = bool(tests["sanitization"] == True) and bool(frame.values.astype(bool).all())
            except Exception as exc:
                row["pb_error"] = str(exc)
            if clean is not None:
                counts = fg_counts(clean, patterns)
                row["fg_instances"] = counts.tolist()
                row["fg_flags"] = (counts > maxima).astype(int).tolist()
                row["ood_rings"] = sum(int(count == 0) for _, count in ring_lookup.process_mol(clean))
                if len(Chem.GetMolFrags(clean)) == 1:
                    row["relax_eligible"] = True
                    result = relax(clean, args.output/"relaxation", i, args.xtb_timeout,
                                   executable, args.threads)
                    row.update(delta_energy_kcal_mol=result["delta_energy_kcal_mol"],
                               rmsd_angstrom=result["rmsd_angstrom"], relax_error=result["error"])
        # Explicit constraints always use raw generated coordinates/graph, including invalid molecules.
        bond, clash = geometry(record, stats)
        constraint = {"bond-length": bond, "bond-angle": angle_metric(record, ref), "steric-clash": clash}
        row_path.write_text(json.dumps({"paper": row, "constraints": constraint}, allow_nan=False))
        per_molecule.append(row)
        constraints.append(constraint)

    def aggregate(rows):
        fg = [r for r in rows if r["fg_flags"] is not None]
        energy = [r["delta_energy_kcal_mol"] for r in rows if r["delta_energy_kcal_mol"] is not None]
        rmsd = [r["rmsd_angstrom"] for r in rows if r["rmsd_angstrom"] is not None]
        return {"percent_valid": 100*sum(r["valid"] for r in rows)/len(rows),
                "percent_pb_valid": 100*sum(r["pb_valid"] for r in rows)/len(rows),
                "percent_valid_full": 100*sum(r["valid_full"] for r in rows)/len(rows),
                "fg_dev": float(np.abs(np.mean([r["fg_flags"] for r in fg], 0)-ref["fg_flag_rates"]).sum()) if fg else None,
                "fg_dev_instances": float(np.abs(np.mean([r["fg_instances"] for r in fg], 0)-ref["fg_instance_rates"]).sum()) if fg else None,
                "ood_rings": sum(r["ood_rings"] for r in fg)/len(fg) if fg else None,
                "median_delta_energy_kcal_mol": float(np.median(energy)) if energy else None,
                "median_relax_rmsd_angstrom": float(np.median(rmsd)) if rmsd else None}
    metrics = aggregate(per_molecule)
    groups = np.array_split(np.random.default_rng(args.seed).permutation(len(records)), min(5, len(records)))
    subsets = [aggregate([per_molecule[int(i)] for i in group]) for group in groups]
    ci = {}
    for key in metrics:
        values = [r[key] for r in subsets]
        ci[key] = {"mean": float(np.mean(values)), "ci95": float(1.96*np.std(values)/np.sqrt(len(values))),
                   "subsets": values} if all(v is not None for v in values) else {"mean": None, "ci95": None, "subsets": values}
    report = {"provenance": provenance, "analysis": analysis_identity, "paper_pooled": metrics,
              "training_data": ref["train_metrics"],
              "paper_5_subsets": ci, "fg_rule_names": names,
              "denominators": {"generated": len(records), "fg_eligible": sum(r["valid_full"] for r in per_molecule),
                  "fg_train_valid": ref["train_valid"], "fg_train_invalid": ref["train_invalid"],
                  "angle_train_degenerate_excluded": ref["invalid_angles"],
                  "angle_generated_collapsed_supported": sum(r["bond-angle"]["collapsed_angles"] for r in constraints),
                  "pb_errors": sum(r["pb_error"] is not None for r in per_molecule),
                  "pb_valid_with_nan_checks": sum(r["pb_valid"] and r.get("pb_nan_checks", 0) > 0 for r in per_molecule),
                  "relax_eligible": sum(r["relax_eligible"] for r in per_molecule),
                  "relax_success": sum(r["rmsd_angstrom"] is not None for r in per_molecule)},
              "constraints": {name: summarize_geometry([r[name] for r in constraints])
                              for name in ("bond-length", "bond-angle", "steric-clash")},
              "notes": ["QM9 experiments; paper table uses GEOM-Drugs, so numbers are not directly comparable.",
                        "fg_dev and percent_valid reproduce official-code flag and largest-fragment definitions.",
                        "fg_dev_instances and percent_valid_full also report the literal paper definitions.",
                        "OOD Rings is unseen ChEMBL ring occurrences per fully valid molecule, not a percentage.",
                        "All-atom xTB relaxation: kcal/mol energy decrease and Angstrom RMSD.",
                        "Angle constraints: train Q.005/Q.995, radian; collapsed generated angles penalized pi.",
                        "Bond/clash constraints reuse existing fixed train statistics; all constraints precede relaxation."]}
    report_path = args.output / "paper_metrics.json"
    pending_report = args.output / "paper_metrics.json.tmp"
    pending_report.write_text(json.dumps(report, indent=2, allow_nan=False))
    pending_report.replace(report_path)
    labels = {"percent_valid": "% Valid", "percent_pb_valid": "% PB-Valid", "fg_dev": "FG Dev. (official code)",
              "fg_dev_instances": "FG Dev. (instances)", "ood_rings": "OOD Rings",
              "median_delta_energy_kcal_mol": "Med. delta Erelax (kcal/mol)",
              "median_relax_rmsd_angstrom": "Med. Relax RMSD (A)"}
    # Paper Table 1 convention: mean of five random subsets +/- 95% CI; pooled kept alongside.
    table = [f"| Metric | Paper style: 5-subset mean +/- 95% CI | All {len(records)} (pooled) | QM9 training data |",
             "|---|---:|---:|---:|"]
    for key, label in labels.items():
        item = ci[key]
        pooled = "N/A" if metrics[key] is None else f"{metrics[key]:.6g}"
        estimate = "N/A" if item["mean"] is None else f'{item["mean"]:.6g} +/- {item["ci95"]:.3g}'
        train = ref["train_metrics"].get(key)
        train = "not computed" if train is None else f"{train:.6g}"
        table.append(f"| {label} | {estimate} | {pooled} | {train} |")
    table += ["", "| Constraint | Mean violation | Pair violation rate | Coverage | Unevaluable |",
              "|---|---:|---:|---:|---:|"]
    for name, result in report["constraints"].items():
        table.append(f'| {name} | {result["violation"]} | {result["violation-rate"]} | {result["coverage"]} | {result["unevaluable"]} |')
    (args.output/"summary.md").write_text("\n".join(table)+"\n")
    print("\n".join(table), flush=True)
    if args.checkpoint is not None:
        # Dataset references are not training jobs; they stay out of the comparison CSV.
        job_csv, combined_csv = export_report(report_path)
        print(f"Saved results: {job_csv}\nUpdated comparison table: {combined_csv}", flush=True)


if __name__ == "__main__":
    main()
