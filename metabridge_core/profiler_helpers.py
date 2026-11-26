"""Helpers for the v0.4 profiler: genus band counts and fraction application."""
from __future__ import annotations

import re
from collections import defaultdict
from typing import Dict, Iterable, Tuple

import numpy as np

from .deconvolution import identity_band


def genus_band_counts(
    reads_blastx_path: str,
    genus_tid: int,
    known_species: Iterable[int],
    taxonomy,
    min_pident: float = 55.0,
    activated_prior: float = 1.0,
    family_tid=None,
) -> Tuple[np.ndarray, int, float]:
    """Count reads of one genus by protein-identity band.

    Only reads whose best hit is a *known congener in this genus* are counted:
    those are the ambiguous ones whose assignment the deconvolution must resolve.
    Reads hitting another genus carry a different kind of information and are
    handled by the router.

    This conditioning must match the one used to calibrate the emission profile
    (``calib_emission.py``): best hit is a known species **in the same genus**.
    Counting all reads indiscriminately shifts the band distribution upward in
    the 65-82% band and biases the solved fraction low.

    Returns (band_counts, n_hits, prior_novel_fraction).
    """
    members = {int(sp) for sp in known_species
               if taxonomy.ancestor_at_rank(int(sp), "genus") == genus_tid}

    # Two-pass: first find each read's GLOBAL best hit (any taxon), then keep
    # only reads whose global best hit falls in this genus and is a known
    # species. This matches the calibration exactly; selecting per-genus maxima
    # would leak reads whose true best hit lies elsewhere.
    best_global: Dict[str, Tuple[float, int, int, float]] = {}
    with open(reads_blastx_path) as f:
        for line in f:
            p = line.rstrip("\n").split("\t")
            if len(p) < 6:
                continue
            q, subject = p[0], p[1]
            try:
                pident, bitscore = float(p[2]), float(p[4])
            except ValueError:
                continue
            if pident < min_pident:
                continue
            mg = re.search(r"genus:(\d+)", subject)
            mt = re.search(r"taxid:(\d+)", subject)
            if not mg or not mt:
                continue
            prev = best_global.get(q)
            if prev is None or bitscore > prev[0]:
                best_global[q] = (bitscore, int(mg.group(1)), int(mt.group(1)), pident)

    counts = np.zeros(4)
    n = 0
    for q, (_, g, tid, pid) in best_global.items():
        # condition: the read's GLOBAL best hit is a known species of THIS genus
        if g != genus_tid:
            continue
        if tid not in members:
            continue
        counts[identity_band(pid)] += 1.0
        n += 1
    return counts, n, activated_prior


def genus_band_counts_by_global_best(
    reads_blastx_path: str,
    genus_tid: int,
    known_species: Iterable[int],
    taxonomy,
    min_pident: float = 55.0,
) -> Tuple[np.ndarray, int]:
    """Identical conditioning to ``calib_emission.py``.

    Two-step: choose each read's global best hit across ALL subjects, then keep
    the read only if that best hit is a known species whose genus is
    ``genus_tid``. Selecting per-genus maxima instead would admit reads whose
    true best hit lies elsewhere, inflating band A and biasing the solved novel
    fraction low (measured: Escherichia 0.089 vs the correct 0.164).
    """
    members = {int(sp) for sp in known_species
               if taxonomy.ancestor_at_rank(int(sp), "genus") == genus_tid}
    best_global: Dict[str, Tuple[float, int, int, float]] = {}
    with open(reads_blastx_path) as f:
        for line in f:
            p = line.rstrip("\n").split("\t")
            if len(p) < 6:
                continue
            q, subject = p[0], p[1]
            try:
                pident, bitscore = float(p[2]), float(p[4])
            except ValueError:
                continue
            if pident < min_pident:
                continue
            mg = re.search(r"genus:(\d+)", subject)
            mt = re.search(r"taxid:(\d+)", subject)
            if not mg or not mt:
                continue
            prev = best_global.get(q)
            if prev is None or bitscore > prev[0]:
                best_global[q] = (bitscore, int(mg.group(1)), int(mt.group(1)), pident)

    counts = np.zeros(4)
    n = 0
    for _, (_, g, tid, pid) in best_global.items():
        if g != genus_tid:
            continue
        if tid not in members:
            continue
        counts[identity_band(pid)] += 1.0
        n += 1
    return counts, n


def apply_genus_fractions(
    pi: np.ndarray,
    space,
    genus_novel_fraction: Dict[int, float],
    taxonomy,
) -> np.ndarray:
    """Redistribute each genus' mass using the deconvolved novel fraction.

    The genus total is preserved exactly (it comes from the EM and is unbiased).
    Within the genus:
      * the novel fraction goes to the latent node;
      * the remainder is split among known congeners by their current pi ratio,
        which preserves the EM's relative evidence among them.
    """
    pi = pi.copy()
    for g, f_novel in genus_novel_fraction.items():
        members = [sp for sp in space.known_species
                   if taxonomy.ancestor_at_rank(sp, "genus") == g
                   and sp in space.index]
        has_latent = g in space.index
        nodes = members + ([g] if has_latent else [])
        if not nodes:
            continue
        total = float(sum(pi[space.idx(n)] for n in nodes))
        if total <= 0:
            continue
        known_total = total * (1.0 - f_novel)
        known_pi_sum = float(sum(pi[space.idx(n)] for n in members))
        if members and known_pi_sum > 0:
            for sp in members:
                pi[space.idx(sp)] = known_total * pi[space.idx(sp)] / known_pi_sum
        elif members:
            for sp in members:
                pi[space.idx(sp)] = known_total / len(members)
        if has_latent:
            pi[space.idx(g)] = total * f_novel
    s = pi.sum()
    return pi / s if s > 0 else pi
