"""Command-line interface for MetaBridge."""

import argparse
from pathlib import Path

from metabridge_cli import benchmark, plot_profile
from metabridge_core import __version__
from metabridge_core.read_ids import QNAME_MODES
from metabridge_core.workflow import register_commands


def profile(args):
    from metabridge_cli.profile_community import run

    run(args.config, args.output, qname_mode=args.qname_mode, threads=args.threads)


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="metabridge",
        description="Profile metagenomes using nucleotide and protein evidence.",
    )
    parser.add_argument(
        "--version", action="version", version=f"%(prog)s {__version__}"
    )
    commands = parser.add_subparsers(dest="command", required=True)
    register_commands(commands)

    prepared = commands.add_parser(
        "profile", help="Fit a sample from prepared evidence"
    )
    prepared.add_argument("--config", required=True, type=Path, help="JSON input map")
    prepared.add_argument(
        "--output", required=True, type=Path, help="New profile directory"
    )
    prepared.add_argument(
        "--qname-mode",
        choices=QNAME_MODES,
        default="mate_normalized",
        help="Join read-pair identifiers by mate-normalized or literal name",
    )
    prepared.add_argument("--threads", type=int, default=1, help="Thread budget for prepared inference")
    prepared.set_defaults(func=profile)

    controlled = commands.add_parser(
        "benchmark", help="Fit the controlled genome mixture"
    )
    benchmark.add_arguments(controlled)
    controlled.set_defaults(func=benchmark.run)

    figure = commands.add_parser(
        "plot", help="Plot mixture weights from a spectrum TSV"
    )
    plot_profile.add_arguments(figure)
    figure.set_defaults(func=plot_profile.run)

    args = parser.parse_args(argv)
    try:
        args.func(args)
    except (ValueError, OSError, RuntimeError) as error:
        parser.exit(1, f"{parser.prog} {args.command}: {error}\n")


if __name__ == "__main__":
    main()
