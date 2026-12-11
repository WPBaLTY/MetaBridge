"""Compatibility entry point for the installed MetaBridge package."""

from metabridge_cli.benchmark import main

__all__ = ["main"]


if __name__ == "__main__":
    main()
