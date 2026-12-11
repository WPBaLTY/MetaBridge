"""Package integrity and benchmark decision tests."""

import hashlib
import unittest
from pathlib import Path

from check_benchmark import deviations


class ReproducibilityTests(unittest.TestCase):
    def test_frozen_module_inventory(self):
        root = Path(__file__).resolve().parents[1]
        manifest = root / "manifests" / "core.sha256"
        entries = {}
        for line in manifest.read_text(encoding="utf-8").splitlines():
            digest, name = line.split()
            self.assertNotIn(name, entries)
            entries[name] = digest
        actual = {
            p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for directory in ("metabridge_core", "metabridge_cli")
            for p in (root / directory).glob("*.py")
        }
        parameters = root / "metabridge_cli/community_parameters.json"
        actual[parameters.relative_to(root).as_posix()] = hashlib.sha256(
            parameters.read_bytes()
        ).hexdigest()
        self.assertEqual(entries, actual)

    def setUp(self):
        self.statistics = {
            "bray_curtis": 0.0785,
            "aitchison": 1.8640,
            "f1@0.01": 0.9090,
            "known_L1": 0.1357,
            "novel_L1": 0.0198,
            "novel_detected_1pct": 5,
            "novel_total": 5,
        }

    def test_percent_point_units(self):
        self.assertEqual(deviations(self.statistics), [])
        self.statistics["known_L1"] *= 100
        self.assertEqual(len(deviations(self.statistics)), 1)

    def test_each_criterion_can_reject_a_result(self):
        for key in self.statistics:
            with self.subTest(key=key):
                self.assertEqual(len(deviations({**self.statistics, key: 0})), 1)

    def test_nonfinite_metrics_are_rejected(self):
        for value in (float("nan"), float("inf"), None):
            with self.subTest(value=value):
                self.assertTrue(deviations({**self.statistics, "aitchison": value}))
