"""Deprecated compatibility shim for the soft-gate ablation."""
from __future__ import annotations

import numpy as np

from .config import MetaBridgeConfig
from .likelihood import DNAFeature, ProteinFeature, TaxaSpace


def joint_likelihood(dna: np.ndarray, prot: np.ndarray, alpha: float,
                     config: MetaBridgeConfig) -> np.ndarray:
    """L_DNA^alpha * L_prot^(1-alpha), renormalised."""
    x = np.power(np.maximum(dna, 1e-12), alpha) * np.power(np.maximum(prot, 1e-12), 1.0 - alpha)
    s = x.sum()
    return x / s if s > 0 else np.full(len(x), 1.0 / len(x))


def soft_species_likelihood(feat: DNAFeature, space: TaxaSpace,
                            config: MetaBridgeConfig) -> np.ndarray:
    """DNA-only soft likelihood over species nodes (used by the ablation)."""
    T = len(space)
    vec = np.full(T, 1e-9)
    total = max(feat.total_kmers, 1)
    for node, cnt in feat.counts.items():
        if node in space.index:
            vec[space.idx(node)] = (cnt + 0.5) / total
    s = vec.sum()
    return vec / s if s > 0 else np.full(T, 1.0 / T)
