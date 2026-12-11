"""Compatibility entry point for the installed MetaBridge package."""

from metabridge_cli.plot_profile import main, state_weights

__all__ = ["main", "state_weights"]


if __name__ == "__main__":
    main()
