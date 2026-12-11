"""Numerical parity with the v1.0.0 dense algorithm and sparse scaling."""

import json
import os
import subprocess
import sys
import time
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np

from metabridge_core.config import MetaBridgeConfig
from metabridge_core.likelihood import (
    DNAFeature,
    ProteinFeature,
    RouteDecision,
    SparseLikelihood,
    TaxaSpace,
    build_likelihood,
)
from metabridge_core.open_world_em import Observation, OpenWorldEM


def dense_v100(observations, space, cfg, lengths):
    """Independent v1.0.0 admission, E step, length correction and pruning."""
    matrix = np.vstack([o.likelihood for o in observations]).astype(float)
    allowed = np.ones(len(space), dtype=bool)
    for node in space.novel_genera + space.novel_families:
        i = space.idx(node)
        allowed[i] = any(
            o.source == "contig"
            and o.contig_len >= cfg.novel_min_contig_len
            and o.n_genes >= cfg.novel_min_genes
            and o.best_pident >= cfg.novel_min_pident
            and o.species_frac < cfg.known_species_kmer_frac
            and o.likelihood[i] >= 0.5
            for o in observations
        )
    matrix[:, ~allowed] = 0.0
    matrix = np.maximum(matrix, 1e-12)
    matrix /= matrix.sum(axis=1, keepdims=True)
    weights = np.array([o.weight for o in observations])
    effective = [max(lengths.get(node, 1.0), 1.0) for node in space.nodes]
    pi = np.full(len(space), 1.0 / len(space))
    for iteration in range(1, cfg.em_max_iter + 1):
        un = matrix * pi
        denom = np.maximum(un.sum(axis=1, keepdims=True), 1e-300)
        gamma = un / denom
        num = (weights[:, None] * gamma).sum(axis=0) / effective
        updated = num / num.sum() if num.sum() > 0 else np.full(len(pi), 1.0 / len(pi))
        updated = np.maximum(updated, cfg.pi_floor)
        updated /= updated.sum()
        converged = np.max(np.abs(updated - pi)) < cfg.em_tol
        pi = updated
        if converged:
            break
    if (~allowed).any():
        pi[~allowed] = 0.0
        pi /= pi.sum()
    return pi, iteration, gamma, np.sum(weights * np.log(denom[:, 0])), allowed


def proc_memory_kib(field):
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.startswith(field + ":"):
            return int(line.split()[1])
    raise RuntimeError(f"/proc/self/status lacks {field}")


def stress_worker():
    n, t = 100_000, 50_000
    # Fresh Linux process; measure from before taxa and observation construction.
    baseline = proc_memory_kib("VmRSS")
    start = time.perf_counter()
    space = TaxaSpace(
        list(range(45000)), list(range(45000, 49000)), list(range(49000, t - 1))
    )
    cfg = MetaBridgeConfig()
    rng = np.random.default_rng(37)
    primary = rng.integers(0, t, size=n)
    secondary = (primary + rng.integers(1, t, size=n)) % t
    obs = [
        Observation(
            str(i),
            1.0 + (i % 7) / 10,
            ((int(a), int(b)), (0.9, 0.1)),
            "contig" if i % 3 else "orphan",
            cfg.novel_min_contig_len,
            cfg.novel_min_genes,
            0.0,
            cfg.novel_min_pident,
        )
        for i, (a, b) in enumerate(zip(primary, secondary))
    ]
    ready = time.perf_counter()
    result = OpenWorldEM(space, cfg, {}).run(obs)
    stop = time.perf_counter()
    peak = proc_memory_kib("VmHWM")
    assert result.host_indices.shape == (n,) and not result.gamma_materialized
    assert np.isclose(result.pi.sum(), 1.0) and result.converged
    print(
        json.dumps(
            dict(
                N=n,
                T=t,
                explicit_entries=2 * n,
                iterations=result.iterations,
                build_seconds=ready - start,
                em_seconds=stop - ready,
                seconds=stop - start,
                baseline_kib=baseline,
                peak_kib=peak,
                incremental_mb=(peak - baseline) * 1024 / 1e6,
            )
        )
    )


class SparseEMTests(unittest.TestCase):
    def test_mixed_observations_against_dense_v100(self):
        cfg = MetaBridgeConfig()
        space = TaxaSpace([1, 2, 3, 4], [11, 12], [21, 22])
        lengths = {n: float(i % 3 + 1) for i, n in enumerate(space.nodes)}
        best = 0.0
        for seed in range(8):
            rng = np.random.default_rng(seed)
            dense, sparse = [], []
            for i in range(160):
                # Species, admitted genus/family, dark and unadmitted genus/family.
                layer = i % 6
                main = [i % 4, 4, 6, 8, 5, 7][layer]
                source = "contig" if layer < 4 else "orphan"
                extra = (main + rng.integers(1, len(space))) % len(space)
                scale = 0.001 if i % 3 else 5.0
                raw = np.zeros(len(space))
                raw[main], raw[extra] = scale, scale * rng.uniform(0.0, 0.19)
                if i % 7 == 0:
                    # Evidence only on an ineligible node makes the two
                    # background levels observable after the gate.
                    raw[extra] = 0.0
                row = np.maximum(raw, 1e-12)
                row /= row.sum()
                cols = np.flatnonzero(raw)
                obs = Observation(
                    str(i),
                    float(rng.uniform(0.0, 9.0)),
                    row,
                    source,
                    cfg.novel_min_contig_len,
                    cfg.novel_min_genes,
                    0.0,
                    cfg.novel_min_pident,
                )
                dense.append(obs)
                sparse.append(
                    replace(
                        obs, likelihood=SparseLikelihood(cols, row[cols], row.min())
                    )
                )
            expected, steps, gamma, ll, active = dense_v100(dense, space, cfg, lengths)
            self.assertEqual(np.flatnonzero(~active).tolist(), [5, 7])
            for rows in (dense, sparse):
                result = OpenWorldEM(space, cfg, lengths).run(rows)
                self.assertFalse(result.gamma_materialized)
                np.testing.assert_array_equal(result.host_indices, gamma.argmax(axis=1))
                np.testing.assert_allclose(
                    result.host_probabilities, gamma.max(axis=1), atol=1e-13
                )
                best = max(best, np.abs(result.pi - expected).max())
                self.assertLess(np.abs(result.pi - expected).max(), 1e-13)
                self.assertEqual(result.iterations, steps)
                self.assertAlmostEqual(result.log_likelihood, ll, places=9)
                np.testing.assert_allclose(result.gamma, gamma, atol=1e-13, rtol=1e-13)
                self.assertTrue(result.gamma_materialized)
        print(
            f"8 seeds, dense/sparse inputs, maximum absolute pi deviation {best:.17g}"
        )

    def test_routed_background_before_em(self):
        space = TaxaSpace([1, 2], [11], [21])
        dna = DNAFeature("a", 5000, 100, {1: 10}, {}, 0.1, 1.0, {1: 10}, 4)
        cfg = MetaBridgeConfig()
        for votes in (0.0, 20.0):
            prot = ProteinFeature("a", [], 90.0, 1, {1: votes}, {}, {})
            route = RouteDecision("species", None, 0.5, "")
            row = build_likelihood(dna, prot, route, space, cfg, sparse=True)
            legacy = np.maximum(
                [0.105 * (1 + votes), 0, 0, 0, cfg.em_pseudocount], 1e-12
            )
            if votes:
                self.assertLess(row.background, 1e-12)
            else:
                self.assertGreater(row.background, 1e-12)
            np.testing.assert_allclose(
                row.dense(len(space)), legacy / legacy.sum(), atol=1e-16
            )

    def test_decode_at_reported_and_rebalanced_pi(self):
        cfg = replace(MetaBridgeConfig(), em_max_iter=1)
        space = TaxaSpace([1, 2], [11], [])
        obs = [
            Observation("a", 1, ([0, 1, 2], [0.6, 0.3, 0.1]), "contig"),
            Observation("b", 2, ([0, 2, 3], [0.2, 0.6, 0.2]), "orphan"),
        ]
        result = OpenWorldEM(space, cfg, {}).run(obs)
        self.assertEqual(result.pi[2], 0)
        gated = np.maximum([[0.6, 0.3, 0, 0], [0.2, 0, 0, 0.2]], 1e-12)
        legacy_hosts = result.host_indices.copy()
        shifted = np.array([0.1, 0.8, 0, 0.1])
        for read_gamma in (False, True):
            if read_gamma:
                np.testing.assert_array_equal(result.gamma.argmax(axis=1), legacy_hosts)
            for pi in (result.pi, shifted):
                posterior = gated * pi
                posterior /= posterior.sum(axis=1, keepdims=True)
                columns, probabilities = result.decode_hosts_at(pi)
                np.testing.assert_array_equal(columns, posterior.argmax(axis=1))
                np.testing.assert_allclose(probabilities, posterior.max(axis=1))
            self.assertEqual(result.gamma_materialized, read_gamma)
        self.assertNotEqual(legacy_hosts[0], result.decode_hosts_at(shifted)[0][0])
        np.testing.assert_array_equal(result.host_indices, legacy_hosts)

    def test_empty_support_and_first_index_on_ties(self):
        space = TaxaSpace([1, 2], [11], [])
        obs = [
            Observation("empty", 1, ([], []), "orphan"),
            Observation("tied", 1, ([1, 0], [0.5, 0.5]), "orphan"),
        ]
        result = OpenWorldEM(space, MetaBridgeConfig(), {}).run(obs)
        np.testing.assert_array_equal(result.host_indices, [0, 0])

    @unittest.skipUnless(
        sys.platform.startswith("linux"),
        "requires Linux procfs resident memory counters",
    )
    def test_sparse_scaling(self):
        root = Path(__file__).resolve().parents[1]
        env = dict(os.environ, PYTHONPATH=str(root))
        child = subprocess.run(
            [sys.executable, __file__, "--stress-worker"],
            cwd=root,
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        metrics = json.loads(child.stdout.strip())
        print("Sparse stress:", child.stdout.strip())
        self.assertLess(metrics["incremental_mb"], 500)
        self.assertLess(metrics["seconds"], 5)


if __name__ == "__main__":
    if "--stress-worker" in sys.argv:
        stress_worker()
    else:
        unittest.main()
