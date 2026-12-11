"""Length-corrected open-world EM on sparse likelihoods with two noise floors."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Sequence

import numpy as np

from .config import MetaBridgeConfig
from .likelihood import LikelihoodRow, TaxaSpace, sparse_parts


FLOOR = 1e-12


@dataclass
class Observation:
    name: str
    weight: float
    likelihood: LikelihoodRow
    source: str
    contig_len: int = 0
    n_genes: int = 0
    species_frac: float = 0.0
    best_pident: float = 0.0


class _PackedLikelihoods:
    """One row background and coordinate-list corrections on allowed columns."""

    def __init__(self, obs, space, cfg):
        n, t = len(obs), len(space)
        self.weights = np.empty(n)
        self.background = np.empty(n)
        gate = np.empty(n, dtype=bool)
        counts = np.empty(n, dtype=np.intp)
        indices, values = [], []
        for i, o in enumerate(obs):
            support = sparse_parts(o.likelihood, t)
            counts[i] = len(support.indices)
            if counts[i] != len(support.values):
                raise ValueError("sparse indices and values have different lengths")
            indices.extend(support.indices)
            values.extend(support.values)
            self.background[i] = support.background
            self.weights[i] = o.weight
            gate[i] = (o.source == "contig" and o.contig_len >= cfg.novel_min_contig_len
                       and o.n_genes >= cfg.novel_min_genes
                       and o.best_pident >= cfg.novel_min_pident
                       and o.species_frac < cfg.known_species_kmer_frac)

        rows = np.repeat(np.arange(n), counts)
        cols = np.asarray(indices)
        if cols.size and (cols.dtype.kind not in "iu" or cols.min() < 0 or cols.max() >= t):
            raise ValueError("sparse likelihood indices must be integer columns in the taxa space")
        cols = cols.astype(np.intp, copy=False)
        vals = np.asarray(values, dtype=float)
        if not np.isfinite(self.background).all() or not np.isfinite(vals).all():
            raise ValueError("likelihoods must be finite")
        if (vals < self.background[rows]).any():
            raise ValueError("sparse support values must be at least the row background")
        if np.any((rows[1:] == rows[:-1]) & (cols[1:] <= cols[:-1])):
            order = np.lexsort((cols, rows))
            r, c = rows[order], cols[order]
            if np.any((r[1:] == r[:-1]) & (c[1:] == c[:-1])):
                raise ValueError("duplicate column in sparse likelihood row")

        allowed = np.zeros(t, dtype=bool)
        allowed[:len(space.known_species)] = True
        allowed[space.idx(space.dark)] = True
        if np.any(gate & (self.background >= 0.5)):
            allowed[:] = True
        allowed[cols[gate[rows] & (vals >= 0.5)]] = True
        self.allowed = allowed

        # v1.0 first resets disallowed entries to zero, then floors every entry.
        # Previously normalized noise on allowed columns can exceed FLOOR.
        np.maximum(self.background, FLOOR, out=self.background)
        delta = np.maximum(vals, FLOOR) - self.background[rows]
        keep = allowed[cols] & (delta > 0)
        self.rows, self.cols, self.delta = rows[keep], cols[keep], delta[keep]
        # Use the original floored value for comparisons so exact ties survive.
        self.explicit = np.maximum(vals[keep], FLOOR)
        n_active = int(allowed.sum())
        self.row_sum = (n_active * self.background + (t - n_active) * FLOOR
                        + np.bincount(self.rows, weights=self.delta, minlength=n))

    def denominators(self, pi):
        return (self.background * pi[self.allowed].sum() + FLOOR * pi[~self.allowed].sum()
                + np.bincount(self.rows, weights=self.delta * pi[self.cols],
                              minlength=len(self.weights)))

    def expected_mass(self, pi, denom):
        weighted = self.weights / denom
        baseline = np.where(self.allowed, np.sum(weighted * self.background),
                            FLOOR * weighted.sum())
        correction = np.bincount(self.cols, weights=weighted[self.rows] * self.delta,
                                 minlength=len(pi))
        return pi * (baseline + correction)

    def winners(self, pi, denom):
        """Compute the exact MAP, breaking ties by column order as numpy does."""
        ai = int(np.argmax(np.where(self.allowed, pi, -np.inf)))
        score = pi[ai] * self.background
        idx = np.full(len(score), ai, dtype=np.intp)
        if not self.allowed.all():
            ii = int(np.argmax(np.where(~self.allowed, pi, -np.inf)))
            other = pi[ii] * FLOOR
            better = (other > score) | ((other == score) & (ii < idx))
            idx[better], score[better] = ii, other
        entries = self.explicit * pi[self.cols]
        base_score = score.copy()
        np.maximum.at(score, self.rows, entries)
        idx[score > base_score] = len(pi)
        tied = entries == score[self.rows]
        np.minimum.at(idx, self.rows[tied], self.cols[tied])
        return idx, score / denom

    def dense_posterior(self, pi, denom):
        # Legacy API: explicit gamma access opts in to this N x T allocation.
        out = np.empty((len(denom), len(pi)))
        for i, background in enumerate(self.background):
            out[i] = np.where(self.allowed, background, FLOOR) * pi
        out[self.rows, self.cols] = self.explicit * pi[self.cols]
        out /= denom[:, None]
        return out


class EMResult:
    def __init__(self, pi, iterations, converged, gamma, active_nodes,
                 node_effective_length, log_likelihood, pre_rebalance_pi=None,
                 *, posterior=None, host_indices=None, host_probabilities=None):
        self.pi = pi
        self.iterations = iterations
        self.converged = converged
        self._gamma = gamma
        self.active_nodes = active_nodes
        self.node_effective_length = node_effective_length
        self.log_likelihood = log_likelihood
        self.pre_rebalance_pi = pre_rebalance_pi
        self._rows = posterior[0] if posterior is not None else None
        self._last_estep = posterior[1:] if posterior is not None else None
        self.host_indices = host_indices
        self.host_probabilities = host_probabilities

    def decode_hosts_at(self, pi):
        """Return MAP columns and probabilities for the supplied mixture fractions."""
        if self._rows is None:
            raise ValueError("posterior decoding requires likelihoods retained by OpenWorldEM.run")
        prior = np.asarray(pi, dtype=float)
        if (prior.shape != self._rows.allowed.shape or not np.isfinite(prior).all()
                or (prior < 0).any() or not np.isclose(prior.sum(), 1.0)):
            raise ValueError("pi must give finite, nonnegative fractions summing to one over all taxa")
        denom = np.maximum(self._rows.denominators(prior), 1e-300 * self._rows.row_sum)
        return self._rows.winners(prior, denom)

    @property
    def gamma_materialized(self) -> bool:
        return self._gamma is not None

    @property
    def gamma(self):
        """Materialize the full legacy posterior only upon explicit access."""
        if self._gamma is None and self._last_estep is not None:
            pi, denom = self._last_estep
            self._gamma = self._rows.dense_posterior(pi, denom)
            self._last_estep = None
        return self._gamma

    @gamma.setter
    def gamma(self, value):
        self._gamma = value
        self._last_estep = None


class OpenWorldEM:
    def __init__(self, space: TaxaSpace, config: MetaBridgeConfig,
                 effective_lengths: Dict[object, float]):
        self.space = space
        self.config = config
        self.effective_lengths = effective_lengths

    def _length_vector(self) -> np.ndarray:
        return np.array([max(self.effective_lengths.get(node, 1.0), 1.0)
                         for node in self.space.nodes], dtype=float)

    def instantiate(self, obs: Sequence[Observation]) -> Dict[object, bool]:
        """A latent node requires at least 0.5 likelihood on a qualifying contig."""
        rows = _PackedLikelihoods(obs, self.space, self.config)
        return dict(zip(self.space.nodes, rows.allowed.tolist()))

    def run(self, obs: Sequence[Observation]) -> EMResult:
        if not len(obs) or self.config.em_max_iter < 1:
            raise ValueError("EM needs observations and at least one iteration")
        rows = _PackedLikelihoods(obs, self.space, self.config)
        lengths = self._length_vector()
        t = len(lengths)
        pi = np.full(t, 1.0 / t)
        converged = False
        for iteration in range(1, self.config.em_max_iter + 1):
            # Scaling a row cancels in its responsibilities; the row sum is
            # retained for the likelihood and v1.0's denominator guard.
            denom = np.maximum(rows.denominators(pi), 1e-300 * rows.row_sum)
            num = rows.expected_mass(pi, denom) / lengths
            total = num.sum()
            updated = num / total if total > 0 else np.full(t, 1.0 / t)
            np.maximum(updated, self.config.pi_floor, out=updated)
            updated /= updated.sum()
            converged = bool(np.max(np.abs(updated - pi)) < self.config.em_tol)
            if converged or iteration == self.config.em_max_iter:
                break
            pi = updated

        # v1.0 returns gamma/LL from the last E step, before the final M step.
        idx, prob = rows.winners(pi, denom)
        ll = float(np.sum(rows.weights * np.log(denom / rows.row_sum)))
        reported = updated.copy()
        if not rows.allowed.all():
            reported[~rows.allowed] = 0.0
            if reported.sum() > 0:
                reported /= reported.sum()
        return EMResult(
            pi=reported, iterations=iteration, converged=converged, gamma=None,
            active_nodes=[n for n, allowed in zip(self.space.nodes, rows.allowed) if allowed],
            node_effective_length=dict(zip(self.space.nodes, lengths)),
            log_likelihood=ll, posterior=(rows, pi, denom),
            host_indices=idx, host_probabilities=prob,
        )
