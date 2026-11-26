"""Module 3b: genus-level mixture deconvolution (v0.4).

Problem this fixes
------------------
v0.3 rebalanced a genus' mass by putting each read into a hard identity band:
  >=97%          -> known species
  85-97%         -> latent novel node
  <85%           -> discarded
This systematically under-counts novel species because a genuine novel genome
still has ~28% of its reads at >=97% identity (conserved housekeeping genes) and
~18% below 65% (fast-evolving regions). Both bands are stolen from / lost to the
novel node, leaving only the middle window.

Measured emission profile (30-genome benchmark, conditional on the best protein
hit being a known congener in the same genus):

    band          known species    novel species
    >=97%              0.9655           0.2796
    82-97%             0.0302           0.5014
    65-82%             0.0036           0.1834

The 82-97% band therefore has a 16.6x likelihood ratio: it is the discriminating
window. Offline validation shows the *ratio* estimator on that single band is
more accurate than a full 3-band mixture MLE (mean novel-fraction error 0.012 vs
0.045), because the >=97% band is only a 3.4x discriminator and adds more noise
than signal.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Optional

import numpy as np

#: Relative protein hit rate of novel vs known reads, r = h_novel / h_known.
#:
#: This is the correction that converts the deconvolved share-of-hit-reads into
#: a share-of-all-reads. Novel genomes are more divergent, so a smaller fraction
#: of their reads produce a DIAMOND hit, which biases the naive share downward.
#:
#: Derivation:
#:     K, N   = known / novel reads in the genus
#:     hk, hn = their per-read protein hit rates, r = hn / hk
#:     Hk = K hk, Hn = N hn
#:     f_cond = Hn / (Hk + Hn)              <- what deconvolution returns
#:     f_abs  = N / (K + N) = f_cond / (f_cond + r (1 - f_cond))
#:
#: Measured on benchmark_30 per hold-out genus: 0.635, 0.603, 0.593, 0.842,
#: 0.846 (mean 0.704). The two high values are the genera whose novel species are
#: closest to their congeners (Aeromonas veronii, Vibrio alginolyticus).
#: A single global value is used because per-genus r is not observable at
#: inference time; the residual per-genus variance is reported in DESIGN_LOCK.
R_NOVEL_HIT_RATIO = 0.70


#: Emission profile calibrated on benchmark_30 (see calib_emission.py).
#: Rows = [>=97%, 82-97%, 65-82%, <65%]
EMISSION_KNOWN = np.array([0.9655, 0.0302, 0.0036, 0.0008])
EMISSION_NOVEL = np.array([0.2796, 0.5014, 0.1834, 0.0356])


def conditional_to_absolute(f_cond: float, r: float = R_NOVEL_HIT_RATIO) -> float:
    """Convert share-of-hit-reads to share-of-all-reads."""
    f_cond = float(np.clip(f_cond, 0.0, 1.0))
    if f_cond <= 0:
        return 0.0
    denom = f_cond + r * (1.0 - f_cond)
    return float(np.clip(f_cond / denom, 0.0, 1.0)) if denom > 0 else 0.0

BAND_EDGES = (97.0, 82.0, 65.0)


def identity_band(pident: float) -> int:
    """0 => >=97 (strain), 1 => 82-97 (species), 2 => 65-82 (genus), 3 => <65."""
    if pident >= BAND_EDGES[0]:
        return 0
    if pident >= BAND_EDGES[1]:
        return 1
    if pident >= BAND_EDGES[2]:
        return 2
    return 3


@dataclass
class DeconvResult:
    novel_fraction: float
    known_fraction: float
    method: str
    n_band_b: float
    n_band_a: float
    n_band_c: float
    raw_ratio: float
    #: the pre-correction estimate (share of protein-hit reads) for diagnostics
    f_conditional: float = 0.0


def deconvolve_novel_fraction(
    band_counts: Iterable[float],
    prior_novel: float = 0.0,
    prior_strength: float = 0.0,
    method: str = "ratio_b",
    convert_to_absolute: bool = True,
    novel_hit_ratio: float = R_NOVEL_HIT_RATIO,
) -> DeconvResult:
    """Estimate the fraction of a genus' reads that come from unsequenced species.

    Parameters
    ----------
    band_counts
        Observed counts in bands [>=97, 82-97, 65-82, <65]. These are counts of
        reads *whose global best protein hit is a known congener of the genus*.
    prior_novel, prior_strength
        Optional Dirichlet-style prior pulling the estimate toward ``prior_novel``
        (used to keep tiny genera stable). ``prior_strength`` is in units of
        pseudo-reads.
    method
        * ``"ratio_b"`` (default) — closed-form ratio estimator on band B.
        * ``"mle"`` — 2-component mixture MLE over bands A/B/C.
        * ``"hard"`` — v0.3 behaviour, band B share. Kept for ablation.
    convert_to_absolute
        When True (default), convert the share-of-hit-reads into a share of all
        reads using the measured relative hit rate ``R_NOVEL_HIT_RATIO``.
    novel_hit_ratio
        r = h_novel / h_known. Only used when ``convert_to_absolute``.

    Returns
    -------
    DeconvResult with ``novel_fraction`` in [0, 1].
    """
    c = np.asarray(list(band_counts), dtype=float)
    if c.size < 4:
        c = np.pad(c, (0, 4 - c.size))
    total = c.sum()
    if total <= 0:
        return DeconvResult(0.0, 1.0, method, 0, 0, 0, 0.0)

    n_a, n_b, n_c = c[0], c[1], c[2]

    if method == "hard":
        frac = n_b / total
        raw = frac
    elif method == "mle":
        obs = c[:3]
        best_f, best_ll = 0.0, -np.inf
        for f in np.linspace(0.0, 1.0, 1001):
            p = f * EMISSION_NOVEL[:3] + (1.0 - f) * EMISSION_KNOWN[:3]
            ll = float(np.sum(obs * np.log(np.maximum(p, 1e-12))))
            if ll > best_ll:
                best_ll, best_f = ll, f
        frac = best_f
        raw = frac
    else:  # ratio_b
        # Let N = total reads with a protein hit, f = novel fraction among them.
        #   observed band-B = N [ f * p_novel_b + (1-f) * p_known_b ]
        p_known_b = EMISSION_KNOWN[1]
        p_novel_b = EMISSION_NOVEL[1]
        denom = total * (p_novel_b - p_known_b)
        if abs(denom) < 1e-12:
            frac = 0.0
        else:
            frac = (n_b - total * p_known_b) / denom
        raw = frac
        frac = float(np.clip(frac, 0.0, 1.0))

    if prior_strength > 0:
        w = prior_strength / (prior_strength + total)
        frac = (1.0 - w) * frac + w * prior_novel

    frac = float(np.clip(frac, 0.0, 1.0))
    f_cond = frac

    if convert_to_absolute:
        frac = conditional_to_absolute(f_cond, r=novel_hit_ratio)
    else:
        frac = f_cond

    return DeconvResult(
        novel_fraction=frac,
        known_fraction=1.0 - frac,
        method=method,
        n_band_b=float(n_b),
        n_band_a=float(n_a),
        n_band_c=float(n_c),
        raw_ratio=float(raw),
        f_conditional=f_cond,
    )


def deconvolve_from_reads(
    pidents: Iterable[float],
    prior_novel: float = 0.0,
    prior_strength: float = 0.0,
    method: str = "ratio_b",
) -> DeconvResult:
    """Convenience wrapper: build band counts from a list of identities."""
    counts = np.zeros(4)
    for pid in pidents:
        counts[identity_band(float(pid))] += 1.0
    return deconvolve_novel_fraction(counts, prior_novel, prior_strength, method)
