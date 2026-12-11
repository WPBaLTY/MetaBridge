"""DNA evidence, protein identity bins and likelihood assignment."""

import unittest

import numpy as np

from metabridge_core import (
    MetaBridgeConfig,
    RouteDecision,
    TaxaSpace,
    Taxonomy,
    build_likelihood,
)
from metabridge_core.deconvolution import (
    conditional_to_absolute,
    deconvolve_novel_fraction,
    identity_band,
)
from metabridge_core.likelihood import parse_kraken_contig_line


class EvidenceTests(unittest.TestCase):
    def setUp(self):
        self.config = MetaBridgeConfig(spatial_windows=4)
        self.tax = Taxonomy(
            {1: 1, 2: 1, 3: 2, 11: 3},
            {1: "no rank", 2: "family", 3: "genus", 11: "species"},
            {},
            {},
        )

    def test_lineage_and_rank_projection(self):
        self.assertEqual(self.tax.lineage(11), [11, 3, 2, 1])
        self.assertEqual(self.tax.ancestor_at_rank(11, "genus"), 3)
        self.assertIsNone(self.tax.ancestor_at_rank(71, "family"))

    def test_lca_of_sibling_species_is_their_shared_genus(self):
        taxonomy = Taxonomy(
            {1: 1, 3: 1, 10: 3, 11: 3},
            {1: "no rank", 3: "genus", 10: "species", 11: "species"},
            {},
            {1: [3], 3: [10, 11]},
        )
        self.assertEqual(taxonomy.lca([10, 11]), 3)
        self.assertEqual(taxonomy.lca([11, 10, 3]), 3)
        self.assertEqual(taxonomy.lca([11, 11]), 11)
        self.assertEqual(taxonomy.lca([11, 1]), 1)
        self.assertEqual(taxonomy.lca([11, 999]), 1)
        self.assertEqual(taxonomy.lca([]), 1)

    def test_species_and_family_fractions_include_unclassified_positions(self):
        record = "C\tfragment\t11\t130\t11:25 2:25 0:50"
        feat = parse_kraken_contig_line(record, self.tax, [11], self.config)
        self.assertEqual(feat.total_kmers, 100)
        self.assertEqual(feat.counts, {11: 25})
        self.assertEqual(feat.window_support, {11: 1})
        self.assertAlmostEqual(feat.species_frac, 0.25)
        self.assertAlmostEqual(feat.family_kmer_frac, 0.25)

    def test_empty_or_malformed_contig_evidence(self):
        for record in ("", "C\ta\t11\tbad\t11:20", "U\ta\t0\t48\t0:0"):
            with self.subTest(record=record):
                self.assertIsNone(
                    parse_kraken_contig_line(record, self.tax, [11], self.config)
                )

    def test_exclusive_genus_likelihood(self):
        space = TaxaSpace([11], [3], [2])
        feat = parse_kraken_contig_line(
            "U\ta\t0\t130\t0:100", self.tax, [11], self.config
        )
        route = RouteDecision("genus", 3, 0.0, "")
        likelihood = build_likelihood(feat, None, route, space, self.config)
        self.assertGreater(likelihood[space.idx(3)], 0.999)
        self.assertGreater(likelihood[space.idx(3)], likelihood[space.idx(11)])
        self.assertAlmostEqual(likelihood.sum(), 1)

    def test_identity_bin_boundaries(self):
        lower = np.nextafter
        for x, band in (
            (97, 0),
            (lower(97, 0), 1),
            (82, 1),
            (lower(82, 0), 2),
            (65, 2),
            (lower(65, 0), 3),
        ):
            with self.subTest(identity=x):
                self.assertEqual(identity_band(x), band)

    def test_hit_fraction_correction(self):
        self.assertAlmostEqual(conditional_to_absolute(1 / 3, 0.5), 0.5)
        self.assertEqual(conditional_to_absolute(0), 0)
        self.assertEqual(conditional_to_absolute(1), 1)

    def test_deconvolution_recovers_mixture_in_second_band(self):
        mixture = 0.25
        second_band = (1 - mixture) * 0.0302 + mixture * 0.5014
        result = deconvolve_novel_fraction(
            [1 - second_band, second_band, 0, 0], convert_to_absolute=False
        )
        self.assertAlmostEqual(result.novel_fraction, mixture)
        self.assertAlmostEqual(result.known_fraction, 1 - mixture)

    def test_empty_identity_bins(self):
        result = deconvolve_novel_fraction([])
        self.assertEqual((result.novel_fraction, result.known_fraction), (0, 1))
