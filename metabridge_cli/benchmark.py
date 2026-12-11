"""Profile a controlled benchmark with its design-specified state registry."""

import argparse
from pathlib import Path

from metabridge_core.read_ids import QNAME_MODES

from .profile_io import output_directory, write_profile


def add_arguments(parser):
    parser.add_argument(
        "--root", type=Path, required=True, help="Prepared benchmark directory"
    )
    parser.add_argument(
        "--output", type=Path, required=True, help="New result directory"
    )
    parser.add_argument(
        "--qname-mode",
        choices=QNAME_MODES,
        default="mate_normalized",
        help="Join read-pair identifiers by mate-normalized or literal name",
    )


def run(args):
    from metabridge_core import MetaBridgeConfig, MetaBridgeProfiler

    with output_directory(args.output) as stage:
        cfg = MetaBridgeConfig(
            qname_mode=args.qname_mode,
            spatial_windows=10,
            spatial_min_window_frac=0.25,
            known_species_kmer_frac=0.50,
            novel_min_pident=65.0,
            synteny_window=2,
            length_correction=False,
            verbose=False,
        )
        profiler = MetaBridgeProfiler.from_benchmark(str(args.root), cfg)
        for key, path in profiler.paths.items():
            if key != "db_species" and not Path(path).is_file():
                raise FileNotFoundError(f"Missing benchmark evidence for {key}: {path}")
        if profiler.manifest["taxid"].duplicated().any():
            raise ValueError("The benchmark design must contain unique target taxids")
        result = profiler.run()
        write_profile(result, stage)
        result.scorecard.to_csv(stage / "scorecard.tsv", sep="\t", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_arguments(parser)
    try:
        run(parser.parse_args())
    except (ValueError, OSError, RuntimeError) as error:
        parser.error(str(error))
