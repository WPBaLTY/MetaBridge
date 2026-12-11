"""Public CLI contracts and wheel resource consistency."""

import io
import json
import unittest
from contextlib import redirect_stderr, redirect_stdout
from importlib.resources import files
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from metabridge_core import __version__
from metabridge_core.cli import main


class CliTests(unittest.TestCase):
    def test_subcommand_help(self):
        expected = {
            "build-db": "--tool-inventory",
            "run": "--cleanup-bam",
            "profile": "--config",
            "benchmark": "--root",
            "plot": "--input",
        }
        for command, option in expected.items():
            with self.subTest(command=command), redirect_stdout(io.StringIO()) as text:
                with self.assertRaises(SystemExit) as status:
                    main([command, "--help"])
                self.assertEqual(status.exception.code, 0)
                self.assertIn(option, text.getvalue())

    def test_version(self):
        with redirect_stdout(io.StringIO()) as text, self.assertRaises(SystemExit):
            main(["--version"])
        self.assertEqual(text.getvalue().strip(), f"metabridge {__version__}")

    def test_profile_dispatch_and_qname_mode(self):
        with patch("metabridge_cli.profile_community.run") as fit:
            main(
                [
                    "profile",
                    "--config",
                    "a.json",
                    "--output",
                    "b",
                    "--qname-mode",
                    "literal",
                ]
            )
        fit.assert_called_once_with(Path("a.json"), Path("b"), qname_mode="literal", threads=1)

    def test_packaged_parameters_match_source_template(self):
        resource = files("metabridge_cli").joinpath("community_parameters.json")
        template = (
            Path(__file__).resolve().parents[1] / "configs/community_parameters.json"
        )
        self.assertEqual(
            json.loads(resource.read_text()), json.loads(template.read_text())
        )

    def test_invalid_plot_never_publishes_partial_output(self):
        with TemporaryDirectory() as temp:
            spectrum = Path(temp) / "spectrum.tsv"
            output = Path(temp) / "figure.svg"
            spectrum.write_text("state\ttaxid\tweight\nDARK\t\t0.5\n", encoding="utf-8")
            with (
                redirect_stderr(io.StringIO()) as text,
                self.assertRaises(SystemExit) as status,
            ):
                main(["plot", "--input", str(spectrum), "--output", str(output)])
            self.assertNotEqual(status.exception.code, 0)
            self.assertIn("sum to one", text.getvalue())
            self.assertFalse(output.exists())
