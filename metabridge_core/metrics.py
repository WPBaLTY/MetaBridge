#!/usr/bin/env python3
"""Metrics for benchmark evaluation (plan section 三.3)."""
from __future__ import annotations

from typing import Dict, Sequence

import numpy as np


def l1(est: np.ndarray, true: np.ndarray) -> float:
    return float(np.abs(est - true).sum())


def l2(est: np.ndarray, true: np.ndarray) -> float:
    return float(np.sqrt(((est - true) ** 2).sum()))


def rmse(est: np.ndarray, true: np.ndarray) -> float:
    return float(np.sqrt(((est - true) ** 2).mean()))


def bray_curtis(est: np.ndarray, true: np.ndarray) -> float:
    denom = est.sum() + true.sum()
    if denom <= 0:
        return 0.0
    return float(np.abs(est - true).sum() / denom)


def aitchison(est: np.ndarray, true: np.ndarray, pseudocount: float = 1e-6) -> float:
    """Aitchison distance on CLR-transformed compositions."""
    e = np.maximum(est, 0) + pseudocount
    t = np.maximum(true, 0) + pseudocount
    e = e / e.sum()
    t = t / t.sum()
    clr_e = np.log(e) - np.mean(np.log(e))
    clr_t = np.log(t) - np.mean(np.log(t))
    return float(np.sqrt(((clr_e - clr_t) ** 2).sum()))


def jensen_shannon(est: np.ndarray, true: np.ndarray, eps: float = 1e-12) -> float:
    e = np.maximum(est, 0)
    t = np.maximum(true, 0)
    if e.sum() <= 0 or t.sum() <= 0:
        return float("nan")
    e = e / e.sum()
    t = t / t.sum()
    m = 0.5 * (e + t)
    kl = lambda a, b: np.sum(np.where(a > 0, a * np.log((a + eps) / (b + eps)), 0.0))
    return float(0.5 * kl(e, m) + 0.5 * kl(t, m))


def false_positive_inflation(est: np.ndarray, true: np.ndarray,
                             known_mask: np.ndarray) -> float:
    """Mean relative inflation of known species caused by hold-outs."""
    num = np.abs(est[known_mask] - true[known_mask]).sum()
    den = true[known_mask].sum()
    return float(num / den) if den > 0 else 0.0


def novel_retention(est: np.ndarray, true: np.ndarray, novel_mask: np.ndarray) -> float:
    den = true[novel_mask].sum()
    if den <= 0:
        return float("nan")
    # clip over-estimation at 1 so over-capture cannot mask under-capture
    rec = np.minimum(est[novel_mask], true[novel_mask]) / np.maximum(true[novel_mask], 1e-12)
    return float(np.mean(rec))


def precision_recall_f1(est_present: np.ndarray, true_present: np.ndarray) -> Dict[str, float]:
    tp = int(np.sum(est_present & true_present))
    fp = int(np.sum(est_present & ~true_present))
    fn = int(np.sum(~est_present & true_present))
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    return {"precision": p, "recall": r, "f1": f1, "tp": tp, "fp": fp, "fn": fn}


def expected_calibration_error(confidences: Sequence[float],
                              correct: Sequence[bool], n_bins: int = 10) -> float:
    if len(confidences) == 0:
        return float("nan")
    conf = np.asarray(confidences, dtype=float)
    y = np.asarray(correct, dtype=float)
    bins = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.sum() == 0:
            continue
        ece += m.mean() * abs(conf[m].mean() - y[m].mean())
    return float(ece)


def summarize(est: np.ndarray, true: np.ndarray, known_mask: np.ndarray,
              novel_mask: np.ndarray, thresholds=(0.001, 0.005, 0.01)) -> Dict[str, float]:
    out = {
        "l1": l1(est, true),
        "rmse": rmse(est, true),
        "bray_curtis": bray_curtis(est, true),
        "aitchison": aitchison(est, true),
        "jensen_shannon": jensen_shannon(est, true),
        "total_estimated": float(est.sum()),
    }
    if novel_mask.any():
        out["novel_retention"] = novel_retention(est, true, novel_mask)
        out["fp_inflation_known"] = false_positive_inflation(est, true, known_mask)
    for thr in thresholds:
        pr = precision_recall_f1(est >= thr, true >= thr)
        out[f"f1@{thr}"] = pr["f1"]
        out[f"precision@{thr}"] = pr["precision"]
        out[f"recall@{thr}"] = pr["recall"]
    return out
