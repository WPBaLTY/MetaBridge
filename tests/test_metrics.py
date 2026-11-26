"""Analytic checks for community composition and target detection."""

import math
import unittest

import numpy as np

from metabridge_core.metrics import (
    aitchison,
    bray_curtis,
    novel_retention,
    precision_recall_f1,
    summarize,
)


class MetricTests(unittest.TestCase):
    def test_bray_curtis_uses_the_sum_of_both_totals(self):
        self.assertAlmostEqual(bray_curtis(np.array([2, 0]), np.array([1, 1])), 0.5)
        self.assertEqual(bray_curtis(np.zeros(2), np.zeros(2)), 0.0)

    def test_aitchison_for_two_coordinates(self):
        pred = np.array([1, 0])
        truth = np.array([0, 1])
        expected = math.sqrt(2) * math.log(2)
        self.assertAlmostEqual(aitchison(pred, truth, pseudocount=1), expected)

    def test_target_detection(self):
        pred = np.array([True, True, False, True])
        truth = np.array([True, False, True, False])
        result = precision_recall_f1(pred, truth)
        self.assertEqual((result["tp"], result["fp"], result["fn"]), (1, 2, 1))
        self.assertAlmostEqual(result["precision"], 1 / 3)
        self.assertAlmostEqual(result["recall"], 0.5)
        self.assertAlmostEqual(result["f1"], 0.4)

    def test_detection_at_the_abundance_threshold(self):
        pred = np.array([0.01, 0.00])
        truth = np.array([0.01, 0.01])
        mask = np.array([True, False])
        result = summarize(pred, truth, mask, ~mask, thresholds=(0.01,))
        self.assertAlmostEqual(result["f1@0.01"], 2 / 3)
        self.assertAlmostEqual(result["total_estimated"], 0.01)

    def test_retention_caps_each_target_before_averaging(self):
        mask = np.array([True, True])
        pred = np.array([0.3, 0.05])
        truth = np.array([0.1, 0.1])
        self.assertAlmostEqual(novel_retention(pred, truth, mask), 0.75)
        self.assertTrue(math.isnan(novel_retention(pred, np.zeros(2), mask)))
