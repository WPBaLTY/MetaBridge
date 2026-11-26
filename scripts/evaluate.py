"""Evaluate abundance estimates on aligned, unique benchmark target nodes."""

import argparse
import csv
from pathlib import Path

import numpy as np
import pandas as pd

from metabridge_core.metrics import (
    aitchison,
    bray_curtis,
    l1,
    precision_recall_f1,
    rmse,
)


def score(table):
    required = {"node", "role", "true_abund", "metabridge"}
    if not required.issubset(table) or table.empty:
        raise ValueError(
            "Expected nonempty node, role, true_abund and metabridge columns"
        )
    if table.node.isna().any() or table.node.duplicated().any():
        raise ValueError("Each benchmark target must map to one distinct node")
    known = table.role.isin(["IN_DB", "IN_DB_RARE"]).to_numpy()
    allowed = {
        "IN_DB",
        "IN_DB_RARE",
        "SPECIES_HOLDOUT",
        "GENUS_HOLDOUT",
        "STRAIN_HOLDOUT",
        "NOVEL_HOLDOUT",
    }
    if not table.role.isin(allowed).all():
        raise ValueError("Unrecognized benchmark role")
    expected = table.true_abund.to_numpy(dtype=float)
    predicted = table.metabridge.to_numpy(dtype=float)
    for values in (expected, predicted):
        if not np.all(np.isfinite(values) & (values >= 0) & (values <= 1)):
            raise ValueError("Abundances must be finite fractions in [0, 1]")
        if values.sum() > 1.00001:
            raise ValueError("Target fractions exceed the full mixture")
    return [
        ("design_target_count", len(table), "nodes"),
        ("design_reference_mass", float(expected.sum()), "fraction"),
        ("estimated_target_mass", float(predicted.sum()), "fraction"),
        ("l1", 100 * l1(predicted, expected), "percentage points"),
        ("known_l1", 100 * l1(predicted[known], expected[known]), "percentage points"),
        (
            "withheld_l1",
            100 * l1(predicted[~known], expected[~known]),
            "percentage points",
        ),
        ("rmse", 100 * rmse(predicted, expected), "percentage points"),
        ("bray_curtis", bray_curtis(predicted, expected), "distance"),
        ("aitchison", aitchison(predicted, expected, pseudocount=1e-6), "distance"),
        (
            "f1_at_1pct",
            precision_recall_f1(predicted >= 0.01, expected >= 0.01)["f1"],
            "fraction",
        ),
        ("withheld_detected_at_1pct", int((predicted[~known] >= 0.01).sum()), "nodes"),
        ("withheld_targets", int((~known).sum()), "nodes"),
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input", type=Path, required=True, help="Benchmark scorecard TSV"
    )
    parser.add_argument("--output", type=Path, required=True, help="New metrics TSV")
    args = parser.parse_args()
    try:
        rows = score(pd.read_csv(args.input, sep="\t", dtype={"node": str}))
    except (OSError, ValueError) as error:
        parser.error(str(error))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh, delimiter="\t", lineterminator="\n")
        writer.writerow(("metric", "value", "unit"))
        writer.writerows(rows)


if __name__ == "__main__":
    main()
