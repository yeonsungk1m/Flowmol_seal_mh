"""Export completed paper evaluations without loading models or generating samples."""
import argparse
import csv
import fcntl
import json
import os
from pathlib import Path
import tempfile

import yaml


def result_row(report_path):
    report_path = Path(report_path).resolve()
    report = json.loads(report_path.read_text())
    provenance = report["provenance"]
    job_dir = Path(provenance["checkpoint"]).resolve().parent.parent
    config_path = job_dir / "config.yaml"
    config = yaml.safe_load(config_path.read_text()) if config_path.exists() else {}
    seal = (config or {}).get("mol_fm", {}).get("seal_config") or {}
    seal_type = seal.get("type", "baseline") if config else "unknown"
    backbone = (seal.get("lossnet") or {}).get("backbone", "graphormer")
    if seal_type in ("baseline", "unknown"):
        experiment = seal_type
    else:
        head = "seal-mh" if seal.get("head_mode", "single") == "multi" else "seal"
        experiment = f"{head}-{seal_type}-{backbone}"
    row = {"job_id": job_dir.name, "experiment": experiment,
           "report_path": str(report_path), **provenance}
    row.update({f"pooled_{key}": value for key, value in report["paper_pooled"].items()})
    row.update({f"train_{key}": value for key, value in report.get("training_data", {}).items()})
    for key, item in report["paper_5_subsets"].items():
        row[f"subset_mean_{key}"] = item["mean"]
        row[f"subset_ci95_{key}"] = item["ci95"]
    for name, metrics in report["constraints"].items():
        prefix = name.replace("-", "_")
        for key, value in metrics.items():
            suffix = key.replace("-", "_")
            if key == "violation":
                suffix += "_radian" if name == "bond-angle" else "_angstrom"
            row[f"{prefix}_{suffix}"] = value
    row.update({f"count_{key}": value for key, value in report["denominators"].items()})
    counts = report["denominators"]
    row["count_relax_failed"] = counts["relax_eligible"] - counts["relax_success"]
    row["count_relax_ineligible"] = counts["generated"] - counts["relax_eligible"]
    for key, value in report["analysis"].items():
        if key == "xtb_version" and "\n" in value:
            # Older reports stored xTB's whole multi-line banner.
            value = next((line.strip(" *") for line in value.splitlines() if "xtb version" in line), value.strip())
        row[f"analysis_{key}"] = json.dumps(value, sort_keys=True) if isinstance(value, (dict, list)) else value
    return job_dir, row


def write_csv(path, rows):
    """Publish a whole CSV atomically, including on shared job filesystems."""
    fields = list(dict.fromkeys(key for row in rows for key in row))
    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="",
                                         dir=path.parent, delete=False) as handle:
            temp_path = Path(handle.name)
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        os.replace(temp_path, path)
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)


def export_report(report_path):
    job_dir, row = result_row(report_path)
    outputs = job_dir.parent
    # Serialize publication and rebuilding across simultaneous evaluation jobs.
    with (outputs / ".flowmol_results.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        write_csv(job_dir / "results.csv", [row])
        rows = []
        for path in sorted(outputs.glob("*/results.csv")):
            with path.open(newline="", encoding="utf-8") as handle:
                saved = list(csv.DictReader(handle))
            # Do not mix unrelated CSV tables with this evaluator's results.
            rows.extend(item for item in saved if "pooled_percent_pb_valid" in item)
        write_csv(outputs / "flowmol_results.csv", rows)
    return job_dir / "results.csv", outputs / "flowmol_results.csv"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outputs", type=Path, default=Path(__file__).resolve().parents[1] / "outputs")
    args = parser.parse_args()
    reports = sorted(args.outputs.glob("*/evaluation_paper/paper_metrics.json"))
    if not reports:
        print("No completed paper evaluations found; no CSV files changed.")
        return
    for report in reports:
        paths = export_report(report)
        print(f"Saved {paths[0]}")
    print(f"Updated {paths[1]}")


if __name__ == "__main__":
    main()
