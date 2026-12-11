"""Compatibility entry point for prepared community profiles."""

import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from metabridge_cli.profile_community import (
    check_hits,
    check_recruitment,
    main,
    nominate,
    read_paths,
    read_species,
    run,
)

__all__ = [
    "check_hits",
    "check_recruitment",
    "main",
    "nominate",
    "read_paths",
    "read_species",
    "run",
]

if __name__ == "__main__":
    main()
