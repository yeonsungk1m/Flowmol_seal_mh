# FlowMol3 paper metrics on the QM9 experiments

From the outer repository root:

```bash
mkdir -p logs
# Already trained jobs (sequentially in one GPU job, or one ID per job):
sbatch slurm/qm9/evaluate.sh 262134 262136 262137
# New training jobs (slurm/qm9/{baseline,seal,seal_mh}.sh) run this automatically.
```

The script selects each run's last.ckpt and generates a fresh 5,000-sample set
with seed 12345, 250 integration steps and batch size 32. Original
`evaluation/` outputs are preserved. Output is `outputs/JOB/evaluation_paper/`:

- `samples.pt`, `sampling_provenance.json`: raw generated graphs/coordinates,
  checkpoint hash and generation parameters.
- `paper_metrics.json`: pooled metrics, five seeded random subsets' means and
  95% CIs, constraint metrics and denominators.
- `summary.md`: readable results table.
- `per_molecule/*.json`: PB checks, FG counts, ring counts, relaxation
  results/failures and constraints, indexed against samples.pt.
- `relaxation/INDEX/`: GFN2-xTB inputs, output coordinates and logs.

After each completed evaluation, CSV tables are also published automatically:

```text
outputs/
  flowmol_results.csv          # One row per completed training job
  258082/
    results.csv               # This job's single-row evaluation table
    evaluation_paper/          # Detailed results and generated structures
  258083/results.csv
  258084/results.csv
```

The CSV records experiment name, checkpoint/hash, sampling settings, all pooled
paper metrics, separate five-subset means/CI half-widths, geometry constraints
and coverage, unevaluable counts, PB errors, and relaxation success/failure
counts. Percent metrics are 0–100; constraint rates/coverage are 0–1. Units are
included in violation column names. Missing/unevaluable values are blank, not
zero. Analysis fingerprints are included to identify incompatible settings.
Existing training `metrics/version_0/metrics.csv` files are not changed.
Re-evaluation replaces the job's row rather than adding duplicates. A file lock
and atomic replacement protect tables when evaluation jobs complete in parallel.
The aggregate includes published per-job result tables, not unfinished jobs.

To export previously completed JSON reports without regenerating or evaluating
any molecules:

```bash
python evaluation/export_results.py --outputs outputs
```

These CSVs belong to the paper evaluator; training's automatic basic evaluation
alone does not create them. Run `slurm/qm9/evaluate.sh` for the full metrics.

Re-running the same command resumes only this new evaluation's matching
provenance and completed per-molecule records. Existing older samples without
checkpoint-hash provenance are not silently reused. Per-molecule failures are
recorded, not replaced by zero relaxation energy or RMSD.

## Definitions and deliberate distinctions

Based on the local `paper/FlowMol3-2508.12629v1.pdf`, Section 3.2, and the
repository's `fm3_evals`/analysis implementation:

- **% Valid**: official code sanitizes the largest connected component.
  `percent_valid` reproduces this; `percent_valid_full` additionally checks
  the entire generated molecule, as described in the paper and our old evaluator.
- **% PB-Valid**: PoseBusters `config="mol"`, including internal energy ratio,
  denominator all samples. Same rule as the official `SampleAnalyzer`:
  sanitization passed and every column truthy after `astype(bool)`, so a check
  PoseBusters could not run (NaN) counts as passed; such molecules are counted
  in `pb_valid_with_nan_checks`.
  Do not use FlowMol's custom pb_config.yaml, whose energy test is commented out.
- **FG Dev.**: Glaxo and Dundee REOS rules, L1 deviation from QM9 train rates.
  Official code counts boolean alerts (match count > rule maximum):
  `fg_dev`. The paper text defines occurrence counts per molecule:
  `fg_dev_instances` reports that separately. Both use fully sanitizable
  molecules as in the original FG evaluation; invalid counts are recorded.
- **OOD Rings**: ring-system occurrences absent from useful_rdkit_utils'
  bundled ChEMBL lookup, divided by fully valid molecules. Not percent unseen
  unique ring types. Package versions and lookup identity are recorded.
- **Med. delta Erelax**: initial minus relaxed GFN2-xTB energy in kcal/mol.
  No MMFF replacement. Uses valid, connected molecules whose optimization
  converged; charge and unpaired electrons are passed to xTB.
- **Med. Relax RMSD**: rigidly aligned all-atom RMSD in Angstrom, same atom
  correspondence before/after relaxation, following the original script.

Pooled values use all generated samples. The second table column of estimates
also reproduces the original five-subset approach (mean of per-subset metrics,
CI = 1.96 * population_std / sqrt(5)). For medians, this mean of five medians
is not the same quantity as the pooled median; both are explicitly labelled.

FG and ring references are built from the converted train graphs with the same
`make_mol` construction and sanitization as generated samples (reference cache
v2, `stats/flowmol_qm9_paper_reference_v2.pt`), not from the SMILES strings.
The same pass records a "QM9 training data" row (% Valid, OOD Rings; FG Dev. is
0 by definition), like the paper's Table 1 first row. `summary.md` leads with
the paper convention (five-subset mean +/- 95% CI).

The paper's published results use GEOM-Drugs. These runs use QM9, so they use a
QM9 train FG reference, not FlowMol's hardcoded downloadable GEOM reference.
They cannot be numerically compared to the GEOM paper table as the same benchmark.

## Explicit constraints

All use raw unrelaxed coordinates, including samples that fail RDKit checks.
Bond length/clash reuse existing `stats/seal_geometry_stats.pt` so prior
definitions remain available. Bond angle is added with an unordered endpoint
key (center element, endpoint element + bond type on each side), trained
Q0.005/Q0.995 bounds, radians, hydrogen included, each angle counted once.
Predicted collapsed angles (bond vector <=1e-8 A) receive pi violation.
Degenerate GT angles are excluded from reference fitting and counted.

For each constraint report molecule-mean violation, pooled supported-pair
violation rate, violating-molecule rate, coverage and unevaluable count.
Unsupported pairs/triplets are excluded from the violation denominator.
No-candidate molecules are not treated as zero-error molecules.

First evaluation builds `stats/flowmol_qm9_paper_reference.pt` from the
converted training split. It contains angle sample counts/bounds and both FG
references, data/rule fingerprints, excluded counts and definition version.
A file lock serializes parallel jobs; later jobs reuse the same cache.
Nothing is fitted on generated samples, validation or test data.

## Runtime requirements

GPU-enabled FlowMol environment, PoseBusters, useful_rdkit_utils with its
Glaxo/Dundee rules and ChEMBL ring lookup, and an `xtb` executable on PATH.
Dependency/resources are checked before sampling. Library-managed resources
may need to be provisioned in advance on clusters without internet access.
Scripts request two CPUs, use one xTB process at a time with two threads,
and retain tqdm progress. xTB timeout defaults to 600 seconds per molecule.
All three runs plus relaxation may exceed the job wall time; completed
per-molecule results can be resumed. Individual submissions are also supported.

The training scripts' automatic basic evaluation is unchanged; this script
is the additional, more expensive paper-metric evaluation.
