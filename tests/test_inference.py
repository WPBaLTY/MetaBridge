"""State admission and abundance estimates for small, identifiable mixtures."""

import unittest
from dataclasses import replace

import numpy as np

from metabridge_core import MetaBridgeConfig, Observation, OpenWorldEM, TaxaSpace


class InferenceTests(unittest.TestCase):
    def setUp(self):
        self.space = TaxaSpace([11], [3], [])
        self.config = MetaBridgeConfig()
        self.solver = OpenWorldEM(self.space, self.config, {})
        self.contig = Observation(
            "fragment",
            1.0,
            np.array([0.25, 0.5, 0.25]),
            "contig",
            contig_len=self.config.novel_min_contig_len,
            n_genes=self.config.novel_min_genes,
            best_pident=self.config.novel_min_pident,
        )

    def test_state_order(self):
        space = TaxaSpace([11, 19], [3, 7], [2])
        self.assertEqual(space.nodes, [11, 19, 3, 7, 2, "DARK"])
        self.assertEqual([space.idx(n) for n in space.nodes], list(range(6)))

    def test_gate_includes_exact_size_identity_and_support_boundaries(self):
        allowed = self.solver.instantiate([self.contig])
        self.assertEqual(allowed, {11: True, 3: True, "DARK": True})

    def test_gate_requires_each_contig_condition(self):
        for changed in (
            {"source": "orphan"},
            {"contig_len": self.contig.contig_len - 1},
            {"n_genes": self.contig.n_genes - 1},
            {"best_pident": self.contig.best_pident - 0.1},
            {"species_frac": self.config.known_species_kmer_frac},
            {"likelihood": np.array([0.26, 0.49, 0.25])},
        ):
            with self.subTest(changed=changed):
                obs = replace(self.contig, **changed)
                self.assertFalse(self.solver.instantiate([obs])[3])

    def test_orphans_cannot_create_an_absent_genus(self):
        orphan = replace(self.contig, source="orphan", weight=25)
        result = self.solver.run([orphan])
        self.assertNotIn(3, result.active_nodes)
        self.assertEqual(result.pi[self.space.idx(3)], 0)
        self.assertAlmostEqual(result.pi.sum(), 1.0)

    def test_weighted_em_counts_and_posteriors(self):
        known = replace(self.contig, weight=7, likelihood=np.array([1, 0, 0]))
        novel = replace(self.contig, weight=3, likelihood=np.array([0, 1, 0]))
        result = self.solver.run([known, novel])
        self.assertTrue(result.converged)
        np.testing.assert_allclose(result.pi, [0.7, 0.3, 0], atol=2e-6)
        np.testing.assert_allclose(result.gamma.sum(axis=1), [1, 1])
        self.assertTrue(np.isfinite(result.log_likelihood))

    def test_weight_is_equivalent_to_repeating_observations(self):
        known = replace(self.contig, likelihood=np.array([1, 0, 0]))
        novel = replace(self.contig, likelihood=np.array([0, 1, 0]))
        weighted = self.solver.run([replace(known, weight=3), novel])
        repeated = self.solver.run([known, known, known, novel])
        np.testing.assert_allclose(weighted.pi, repeated.pi)

    def test_effective_lengths_rescale_expected_counts(self):
        known = replace(self.contig, weight=4, likelihood=np.array([1, 0, 0]))
        novel = replace(self.contig, weight=1, likelihood=np.array([0, 1, 0]))
        result = OpenWorldEM(self.space, self.config, {11: 2}).run([known, novel])
        np.testing.assert_allclose(result.pi, [2 / 3, 1 / 3, 0], atol=2e-6)
