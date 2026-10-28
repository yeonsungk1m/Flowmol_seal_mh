#!/usr/bin/env python3
"""Score saved conditional conformers.

Metrics, RMSD bins, and GBI each run only when enabled in the config.
RMSD bins compare two saved runs on the same sample. GBI updates every
generated conformer, then reports recall and precision at each step.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from common import (  # noqa: E402
    apply_molecule_limit,
    generated_file,
    prepare_config,
    resolve,
    run_spec,
)
from conditional_sampling import load_checkpoint  # noqa: E402
from evaluate_conformers import comparison_row, evaluate_molecules  # noqa: E402
from gbi_ensemble import plot_gbi, run_gbi_molecule, score_trajectory, summarize_steps  # noqa: E402
from gold import gold_by_id, resolve_gold  # noqa: E402
from result_io import write_csv  # noqa: E402
from rmsd_bins import bin_comparison, plot_width  # noqa: E402


CONFORMER_FIELDS = [
    "molecule_id", "conformer_id", "n_atoms", "n_heavy", "n_gold",
    "min_rmsd", "nearest_gold_index", "kabsch_min_rmsd", "symmetry_fallback_pairs",
    "bond_length_mae", "bond_angle_mae", "torsion_error", "steric_clash_rate",
    "n_clash_pairs", "n_eligible_pairs", "mmff_energy", "mmff_strain",
]
MOLECULE_FIELDS = [
    "molecule_id", "n_generated", "n_gold", "n_atoms", "n_heavy",
    "cov_r", "cov_p", "amr_r", "amr_p",
    "recall_coverage", "precision_coverage", "recall_amr", "precision_amr",
]
SUMMARY_FIELDS = [
    "model", "n_molecules", "n_conformers", "n_gold", "rmsd_threshold", "rmsd_mode",
    "recall_coverage", "precision_coverage", "recall_amr", "precision_amr",
    "bond_length_mae", "bond_angle_mae", "torsion_error", "steric_clash_rate",
]
BIN_FIELDS = [
    "bin_width", "reference", "other", "bin_index", "bin_left", "bin_right", "bin_label",
    "n_pairs", "n_molecules", "small_sample",
    "reference_rmsd", "reference_rmsd_ci", "other_rmsd", "other_rmsd_ci",
    "reference_bond_length_mae", "reference_bond_length_mae_ci",
    "other_bond_length_mae", "other_bond_length_mae_ci",
    "reference_bond_angle_mae", "reference_bond_angle_mae_ci",
    "other_bond_angle_mae", "other_bond_angle_mae_ci",
    "reference_torsion_error", "reference_torsion_error_ci",
    "other_torsion_error", "other_torsion_error_ci",
    "reference_steric_clash_rate", "reference_steric_clash_rate_ci",
    "other_steric_clash_rate", "other_steric_clash_rate_ci",
]
EXCLUSION_FIELDS = [
    "molecule_id", "conformer_id", "reason", "reference_rmsd", "other_rmsd",
    "reference_bin", "other_bin",
]
GBI_FIELDS = [
    "molecule_id", "step", "n_generated", "n_gold",
    "recall_coverage", "precision_coverage", "recall_amr", "precision_amr",
    "recall_bond_length_mae", "precision_bond_length_mae",
    "recall_bond_angle_mae", "precision_bond_angle_mae",
    "recall_torsion_error", "precision_torsion_error",
    "recall_steric_clash_rate", "precision_steric_clash_rate",
]


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=HERE / "config.yaml")
    parser.add_argument("--smoke", action="store_true")
    return parser.parse_args()


def _load_generated(config, name: str) -> dict:
    path = generated_file(config, name)
    if not path.is_file():
        raise FileNotFoundError(
            f"No saved conformers for run {name!r}: {path}\n"
            f"Generate them with: python evaluation/Evaluation_conditional/generate.py --run {name}"
        )
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if payload.get("conditioning_status") != "approximate":
        raise RuntimeError(f"{name} conformers are not marked as approximate conditional samples")
    return payload


def _named_metrics(model_name: str, evaluation: dict, metrics_cfg: dict, n_gold: int) -> dict:
    row = comparison_row(
        model_name,
        evaluation,
        float(metrics_cfg["rmsd_threshold"]),
        str(metrics_cfg["rmsd_mode"]),
    )
    row["n_gold"] = n_gold
    row["recall_coverage"] = row["cov_r"]
    row["precision_coverage"] = row["cov_p"]
    row["recall_amr"] = row["amr_r"]
    row["precision_amr"] = row["amr_p"]
    return row


def _annotate_molecules(rows: list) -> list:
    for row in rows:
        row["recall_coverage"] = row["cov_r"]
        row["precision_coverage"] = row["cov_p"]
        row["recall_amr"] = row["amr_r"]
        row["precision_amr"] = row["amr_p"]
    return rows


def run_metrics(config, generated_by_name, gold) -> dict:
    by_id = gold_by_id(gold)
    evaluations = {}
    summary = []
    for name, generated in generated_by_name.items():
        used_ids = [int(molecule["molecule_id"]) for molecule in generated["molecules"]]
        n_gold = int(sum(int(by_id[molecule_id]["n_gold"]) for molecule_id in used_ids))
        evaluation = evaluate_molecules(generated["molecules"], by_id, config["metrics"])
        evaluations[name] = evaluation
        destination = generated_file(config, name).parents[1] / "metrics"
        write_csv(destination / "per_conformer.csv", evaluation["conformers"], CONFORMER_FIELDS)
        write_csv(destination / "per_molecule.csv", _annotate_molecules(evaluation["molecules"]), MOLECULE_FIELDS)
        summary.append(_named_metrics(name, evaluation, config["metrics"], n_gold))
        print(
            f"{name} recall_amr={summary[-1]['recall_amr']:.4f} "
            f"precision_amr={summary[-1]['precision_amr']:.4f} "
            f"recall_coverage={summary[-1]['recall_coverage']:.4f} "
            f"precision_coverage={summary[-1]['precision_coverage']:.4f}",
            flush=True,
        )
    comparison = resolve(config.get("output_dir") or "evaluation/Evaluation_conditional/results") / "comparison"
    write_csv(comparison / "metrics.csv", summary, SUMMARY_FIELDS)
    return evaluations


def run_bins(config, evaluations: dict) -> None:
    compare = config["compare"]
    reference_name = compare["reference"]
    other_name = compare["other"]
    for name in (reference_name, other_name):
        if name not in evaluations:
            raise RuntimeError(f"RMSD bins need saved metrics for run {name!r}")
    reference_generated = _load_generated(config, reference_name)
    other_generated = _load_generated(config, other_name)
    if reference_generated.get("noise_sha1") != other_generated.get("noise_sha1"):
        raise RuntimeError(
            "The two runs were not drawn from the same noise. "
            "RMSD bins only keep a sample when both models used that sample."
        )
    reference_spec = run_spec(config, reference_name)
    other_spec = run_spec(config, other_name)
    bin_cfg = config["rmsd_bins"]
    root = resolve(config.get("output_dir") or "evaluation/Evaluation_conditional/results") / "comparison" / "rmsd_bins"
    for width in bin_cfg["widths"]:
        result = bin_comparison(
            evaluations[reference_name]["conformers"],
            evaluations[other_name]["conformers"],
            reference_name,
            other_name,
            float(width),
            float(bin_cfg["max_rmsd"]),
            float(config["metrics"]["ci_z"]),
            int(config["metrics"]["min_bin_samples"]),
        )
        tag = f"{float(width):g}".replace(".", "p")
        folder = root / f"width_{tag}"
        write_csv(folder / "bins.csv", result["rows"], BIN_FIELDS)
        write_csv(folder / "excluded.csv", result["excluded"], EXCLUSION_FIELDS)
        plot_width(
            result,
            folder / "bins.png",
            str(reference_spec.get("label", reference_name)),
            str(other_spec.get("label", other_name)),
            reference_spec,
            other_spec,
            config.get("plot", {}),
        )
        print(
            f"bin width {width:g}: kept {result['n_kept']}/{result['n_pairs']} same-bin samples",
            flush=True,
        )


def run_gbi(config, generated_by_name, gold) -> None:
    by_id = gold_by_id(gold)
    gbi_cfg = config["gbi"]
    metrics_cfg = dict(config["metrics"])
    if gbi_cfg.get("rmsd_mode"):
        metrics_cfg["rmsd_mode"] = str(gbi_cfg["rmsd_mode"])
    names = list(gbi_cfg.get("runs") or generated_by_name.keys())
    device_name = str(gbi_cfg.get("device") or config["sampling"].get("device", "auto"))
    if device_name == "auto":
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_name)
    summaries = {}
    for name in names:
        generated = generated_by_name[name]
        checkpoint = Path(str(generated["checkpoint"]))
        model, _hyper = load_checkpoint(checkpoint, device)
        model.eval()
        rows = []
        molecules = list(generated["molecules"])
        limit = int(gbi_cfg.get("limit_molecules") or 0)
        if limit:
            molecules = molecules[:limit]
        print(f"gbi {name} molecules={len(molecules)} iters={gbi_cfg['num_iters']}", flush=True)
        for index, molecule in enumerate(molecules, start=1):
            molecule_id = int(molecule["molecule_id"])
            trajectory = run_gbi_molecule(
                model,
                molecule,
                int(gbi_cfg["num_iters"]),
                float(gbi_cfg["eps"]),
                int(gbi_cfg["batch_size"]),
                device,
            )
            rows.extend(score_trajectory(molecule, by_id[molecule_id], trajectory, metrics_cfg))
            print(f"gbi {name} {index}/{len(molecules)} molecule={molecule_id}", flush=True)
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
        summary = summarize_steps(rows)
        destination = generated_file(config, name).parents[1] / "gbi"
        write_csv(destination / "per_molecule_steps.csv", rows, GBI_FIELDS)
        write_csv(destination / "summary.csv", summary, list(summary[0].keys()))
        spec = run_spec(config, name)
        summaries[name] = {"rows": summary, "label": spec.get("label", name), "style": spec}
        for record in summary:
            print(
                f"{name} step {record['step']}: recall_amr={record['recall_amr']:.4f} "
                f"precision_amr={record['precision_amr']:.4f}",
                flush=True,
            )
    if summaries:
        comparison = resolve(config.get("output_dir") or "evaluation/Evaluation_conditional/results") / "comparison" / "gbi"
        plot_gbi(summaries, comparison / "steps.png", config.get("plot", {}))


def main() -> None:
    args = parse_args()
    config = apply_molecule_limit(prepare_config(args.config, smoke=args.smoke))
    analyses = config["analyses"]
    names = [spec["name"] for spec in config["runs"]]
    if analyses.get("gbi") and config["gbi"].get("runs"):
        names = list(dict.fromkeys(list(names) + list(config["gbi"]["runs"])))
    if analyses.get("rmsd_bins"):
        names = list(dict.fromkeys(names + [config["compare"]["reference"], config["compare"]["other"]]))
    generated_by_name = {name: _load_generated(config, name) for name in names}
    gold = resolve_gold(config)
    print(
        f"gold source={gold['source']} molecules={gold['n_molecules']} "
        f"val={gold['n_val']} test={gold['n_test']} conformers={gold['n_conformers']}",
        flush=True,
    )
    evaluations = {}
    if analyses.get("metrics") or analyses.get("rmsd_bins"):
        evaluations = run_metrics(config, generated_by_name, gold)
    if analyses.get("rmsd_bins"):
        run_bins(config, evaluations)
    if analyses.get("gbi"):
        run_gbi(config, generated_by_name, gold)


if __name__ == "__main__":
    main()
