"""CSV helpers for the conditional conformer evaluation."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import numpy as np


def _cell(value):
    if value is None:
        return ""
    if isinstance(value, (float, np.floating)):
        value = float(value)
        if not np.isfinite(value):
            return ""
        return value
    if isinstance(value, (np.integer,)):
        return int(value)
    return value


def write_csv(path: Path, rows: Sequence[Mapping], fieldnames: Sequence[str]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fieldnames), extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: _cell(row.get(key)) for key in fieldnames})


def read_csv(path: Path) -> list:
    with Path(path).open(newline="") as handle:
        return list(csv.DictReader(handle))


def as_float(value):
    if value is None or value == "":
        return np.nan
    return float(value)


def column(rows: Iterable[Mapping], key: str) -> np.ndarray:
    return np.asarray([as_float(row.get(key)) for row in rows], dtype=np.float64)
