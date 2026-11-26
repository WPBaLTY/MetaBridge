"""Module 3: open-world EM with hierarchical latent nodes.

The M-step is length-corrected exactly as in the plan:

    pi_t^(r+1) = sum_n c_n gamma_nt / L_t  /  sum_t' sum_n c_n gamma_nt' / L_t'

Two departures from the plan's prose, both forced by the MVP diagnosis:

* latent nodes are *instantiated* only from contigs that pass the contig-only
  ignition gate (length, gene count, protein identity, species-kmer depletion),
  and any node that never ignites is pruned from the final spectrum instead of
  being left with a small floor mass;
* orphan reads can only add mass to nodes already instantiated by contigs.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import numpy as np

from .config import MetaBridgeConfig
from .likelihood import TaxaSpace


@dataclass
class Observation:
    name: str
    weight: float            # pair-equivalent weight
    likelihood: np.ndarray   # length T, normalised
    source: str              # "contig" | "orphan" | "orphan_dark"
    contig_len: int = 0
    n_genes: int = 0
    species_frac: float = 0.0
    best_pident: float = 0.0


@dataclass
class EMResult:
    pi: np.ndarray
    iterations: int
    converged: bool
    gamma: np.ndarray                 # (N, T) posterior
    active_nodes: List[object]
    node_effective_length: Dict[object, float]
    log_likelihood: float
    #: the raw EM spectrum before any post-hoc within-genus rebalancing
    pre_rebalance_pi: Optional[np.ndarray] = None


class OpenWorldEM:
    def __init__(self, space: TaxaSpace, config: MetaBridgeConfig,
                 effective_lengths: Dict[object, float]):
        self.space = space
        self.config = config
        self.effective_lengths = effective_lengths

    # ------------------------------------------------------------------
    def _length_vector(self) -> np.ndarray:
        T = len(self.space)
        L = np.ones(T)
        for node, idx in self.space.index.items():
            L[idx] = max(self.effective_lengths.get(node, 1.0), 1.0)
        return L

    # ------------------------------------------------------------------
    def instantiate(
        self,
        obs: Sequence[Observation],
    ) -> Dict[object, bool]:
        """Return which latent nodes are allowed to exist.

        A latent node exists iff at least one contig-observation satisfies all
        of: source == 'contig', length >= min, genes >= min, and its likelihood
        mass on that node is dominant (>= 0.5).
        """
        cfg = self.config
        allowed: Dict[object, bool] = {n: True for n in self.space.known_species}
        for n in self.space.novel_genera + self.space.novel_families:
            allowed[n] = False
        allowed[self.space.dark] = True

        for o in obs:
            if o.source != "contig":
                continue
            if o.contig_len < cfg.novel_min_contig_len or o.n_genes < cfg.novel_min_genes:
                continue
            if o.best_pident < cfg.novel_min_pident:
                continue
            if o.species_frac >= cfg.known_species_kmer_frac:
                continue
            for n in self.space.novel_genera + self.space.novel_families:
                if o.likelihood[self.space.idx(n)] >= 0.5:
                    allowed[n] = True
        return allowed

    # ------------------------------------------------------------------
    def run(self, obs: Sequence[Observation]) -> EMResult:
        cfg = self.config
        allowed = self.instantiate(obs)
        T = len(self.space)

        # zero out disallowed latent nodes and renormalise each observation
        L = np.vstack([o.likelihood for o in obs]).astype(float)
        W = np.array([o.weight for o in obs], dtype=float)
        for n, ok in allowed.items():
            if not ok and n not in self.space.known_species and n != self.space.dark:
                L[:, self.space.idx(n)] = 0.0
        L = np.maximum(L, 1e-12)
        L /= L.sum(axis=1, keepdims=True)

        Lvec = self._length_vector()
        pi = np.full(T, 1.0 / T)
        # start with observed marginal so inactive nodes fall out fast
        gamma = None
        converged = False
        ll = 0.0
        for it in range(1, cfg.em_max_iter + 1):
            un = L * pi[None, :]
            denom = un.sum(axis=1, keepdims=True)
            gamma = un / np.maximum(denom, 1e-300)
            ll = float(np.sum(W * np.log(np.maximum(denom[:, 0], 1e-300))))

            num = (W[:, None] * gamma).sum(axis=0) / Lvec
            s = num.sum()
            if s <= 0:
                pi_new = np.full(T, 1.0 / T)
            else:
                pi_new = num / s
            pi_new = np.maximum(pi_new, cfg.pi_floor)
            pi_new /= pi_new.sum()

            if np.max(np.abs(pi_new - pi)) < cfg.em_tol:
                pi = pi_new
                converged = True
                break
            pi = pi_new

        # prune inactive latent nodes from the reported spectrum
        inactive = [self.space.idx(n) for n, ok in allowed.items()
                    if not ok and n not in self.space.known_species and n != self.space.dark]
        if inactive:
            pi = pi.copy()
            pi[inactive] = 0.0
            tot = pi.sum()
            if tot > 0:
                pi /= tot

        active = [n for n, ok in allowed.items() if ok]
        return EMResult(
            pi=pi,
            iterations=it,
            converged=converged,
            gamma=gamma,
            active_nodes=active,
            node_effective_length={n: Lvec[self.space.idx(n)] for n in self.space.nodes},
            log_likelihood=ll,
        )
