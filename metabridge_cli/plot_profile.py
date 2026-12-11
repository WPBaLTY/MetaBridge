"""Plot aggregate state weights for one fitted community."""

import argparse
import csv
import math
from pathlib import Path
from tempfile import TemporaryDirectory

COLORS = {
    "KNOWN_SPECIES": "#486b7f",
    "NOVEL_G": "#248678",
    "NOVEL_F": "#ab803d",
    "DARK": "#a9b0b3",
}


def state_weights(path):
    masses = dict.fromkeys(COLORS, 0.0)
    seen = set()
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, delimiter="\t")
        if set(reader.fieldnames or []) != {"state", "taxid", "weight"}:
            raise ValueError("Expected state, taxid and weight columns")
        for row in reader:
            state, taxid, value = row["state"], row["taxid"], float(row["weight"])
            if state not in masses or not math.isfinite(value) or value < 0:
                raise ValueError("Invalid state or mixture weight")
            if (state == "DARK") != (taxid == "") or (state, taxid) in seen:
                raise ValueError("Invalid or duplicated state identifier")
            seen.add((state, taxid))
            masses[state] += value
    if not math.isclose(sum(masses.values()), 1, abs_tol=1e-9):
        raise ValueError("Mixture weights must sum to one")
    return masses


def add_arguments(parser):
    parser.add_argument("--input", type=Path, required=True, help="Spectrum TSV")
    parser.add_argument(
        "--output", type=Path, required=True, help="New SVG, PDF or PNG file"
    )


def run(args):
    if args.output.exists() or args.output.suffix.lower() not in {
        ".png",
        ".svg",
        ".pdf",
    }:
        raise ValueError("Supply a new SVG, PDF or PNG output file")
    masses = state_weights(args.input)
    try:
        import matplotlib.pyplot as plt
    except ModuleNotFoundError as error:
        if error.name != "matplotlib":
            raise
        raise RuntimeError(
            "Install the plot extra with pip install 'metabridge[plot]'"
        ) from error
    plt.rcParams.update({"svg.fonttype": "none", "pdf.fonttype": 42, "font.size": 9})
    fig, ax = plt.subplots(figsize=(4.3, 2.6), layout="constrained")
    labels = ["Known species", "Unresolved genus", "Unresolved family", "Dark"]
    bars = ax.barh(
        labels, [100 * v for v in masses.values()], color=list(COLORS.values())
    )
    ax.invert_yaxis()
    ax.set(xlim=(0, 112), xticks=range(0, 101, 25), xlabel="Mixture weight (%)")
    ax.bar_label(bars, fmt="%.2f", padding=4, fontsize=8)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as temp:
        image = Path(temp) / args.output.name
        fig.savefig(image, dpi=600, facecolor="white")
        plt.close(fig)
        with args.output.open("xb") as output:
            output.write(image.read_bytes())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_arguments(parser)
    try:
        run(parser.parse_args())
    except (ValueError, OSError, RuntimeError) as error:
        parser.error(str(error))
