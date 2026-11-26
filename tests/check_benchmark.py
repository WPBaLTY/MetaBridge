"""Check numerical tolerances for the 30-genome composition benchmark."""

import argparse
import csv
import json
import math
from pathlib import Path


def scorecard_metrics(path):
    """Compute distances on all 30 targets, retaining the reported totals."""
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream, delimiter="\t"))
    known_roles = {"IN_DB", "IN_DB_RARE"}
    if len(rows) != 30 or len({row["taxid"] for row in rows}) != 30:
        raise ValueError("Expected 30 unique target taxids")
    if any(row["role"] not in known_roles | {"SPECIES_HOLDOUT"} for row in rows):
        raise ValueError("Unexpected benchmark role")
    truth = [float(row["true_abund"]) for row in rows]
    pred = [float(row["metabridge"]) for row in rows]
    if any(not math.isfinite(v) or v < 0 for v in truth + pred):
        raise ValueError("Abundances must be finite and nonnegative")
    if math.fsum(truth) <= 0:
        raise ValueError("Truth abundance total must be positive")
    differences = [abs(p - t) for p, t in zip(pred, truth)]
    log_ratios = [math.log((p + 1e-6) / (t + 1e-6)) for p, t in zip(pred, truth)]
    mean_log_ratio = math.fsum(log_ratios) / len(rows)
    true_positive = sum(p >= 0.01 and t >= 0.01 for p, t in zip(pred, truth))
    detected = sum(p >= 0.01 for p in pred) + sum(t >= 0.01 for t in truth)
    held_out = [r["role"] == "SPECIES_HOLDOUT" for r in rows]
    return {
        "bray_curtis": math.fsum(differences) / (math.fsum(pred) + math.fsum(truth)),
        "aitchison": math.sqrt(
            math.fsum((v - mean_log_ratio) ** 2 for v in log_ratios)
        ),
        "f1@0.01": 2 * true_positive / detected if detected else 0.0,
        "known_L1": math.fsum(d for d, held in zip(differences, held_out) if not held),
        "novel_L1": math.fsum(d for d, held in zip(differences, held_out) if held),
        "novel_detected_1pct": sum(
            held and p >= 0.01 for held, p in zip(held_out, pred)
        ),
        "novel_total": sum(held_out),
    }


def deviations(metrics):
    """Return discrepancies after rounding to the benchmark's stated precision."""
    criteria = [
        ("bray_curtis", 0.0785, 0.0005, 1, 4),
        ("aitchison", 1.8640, 0.0050, 1, 4),
        ("f1@0.01", 0.9090, 0.0020, 1, 4),
        ("known_L1", 13.57, 0.05, 100, 2),
        ("novel_L1", 1.98, 0.05, 100, 2),
    ]
    failures = []
    for key, expected, tolerance, scale, decimals in criteria:
        raw = metrics[key]
        if type(raw) not in (int, float) or not math.isfinite(raw):
            failures.append(f"{key}: expected a finite number")
            continue
        observed = round(raw * scale, decimals)
        if abs(observed - expected) > tolerance:
            failures.append(f"{key}: {observed} outside {expected} +/- {tolerance}")
    if metrics["novel_detected_1pct"] != 5 or metrics["novel_total"] != 5:
        failures.append("Expected detection of all five held-out targets at 1%")
    return failures


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--metrics", type=Path, help="JSON benchmark statistics")
    source.add_argument(
        "--scorecard", type=Path, help="Tab-separated target abundances"
    )
    args = parser.parse_args()
    try:
        if args.scorecard:
            metrics = scorecard_metrics(args.scorecard)
        else:
            metrics = json.loads(args.metrics.read_text(encoding="utf-8"))
        failures = deviations(metrics)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.exit(2, f"Invalid benchmark input: {exc}\n")
    if failures:
        parser.exit(1, "\n".join(failures) + "\n")
    print("Six benchmark criteria met.")


if __name__ == "__main__":
    main()
