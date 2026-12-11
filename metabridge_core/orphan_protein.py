"""Module 1 orphan stream: protein-rescued abundance.

The plan requires the orphan stream to carry both nucleotide minimizers and
six-frame translated protein seeds. MVP established that the nucleotide side is
useless for hold-outs (Kraken2 returns `0:234` on 61% of their orphan reads), so
the protein side is what actually makes the open-world estimate work.

This module consumes a DIAMOND blastx table over orphan segments and produces
per-orphan-genus pair counts, which then enter the EM as genus-level
observations -- exactly like the contig genus observations, but without the
ability to *instantiate* a node (plan reef 2).
"""
from __future__ import annotations

import re
from collections import Counter, defaultdict
from typing import Dict, Iterable, Optional, Tuple

import numpy as np

from .read_ids import fragment_id
from .segment_ledger import load_orphan_map, open_text


def orphan_protein_counts(
    blastx_path: str,
    novel_genera: Iterable[int],
    known_genera: Iterable[int],
    min_pident: float = 55.0,
    min_bitscore_ratio: float = 0.9,
    within_species_pident: float = 97.0,
    qname_mode: str = "mate_normalized",
    recruited=(),
    orphan_id_map=None,
    genus_of=None,
) -> Dict[str, object]:
    """Return per-genus orphan pair counts split by protein identity.

    The split is the plan's nucleotide-protein divergence signature applied to
    reads: an orphan whose best protein match is the *species* itself (identity
    >= within-species threshold) must come from a species already in the DB; an
    orphan matching only at genus-level identity is consistent with an
    unsequenced congener.

    Returns a dict with keys
        novel_counts, known_counts : genus -> pair count
        n_pairs_scored
    """
    novel = {int(g) for g in novel_genera}
    known = {int(g) for g in known_genera}

    aliases = load_orphan_map(orphan_id_map) if qname_mode != "literal" else {}
    per_query_best = {}
    with open_text(blastx_path) as f:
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
            tid = int(mt[1]) if mt else None
            g = int(mg[1]) if mg else (genus_of or {}).get(tid)
            if not g:
                continue
            if qname_mode != "literal":
                q = fragment_id(aliases.get(q, q), qname_mode)
                if q in recruited:
                    continue
            prev = per_query_best.get(q)
            if prev is None or bitscore > prev[0]:
                per_query_best[q] = (bitscore, g, pident, tid)

    per_pair = {}
    for q, (bs, g, pid, tid) in per_query_best.items():
        if qname_mode == "literal":
            pair = q.rsplit("_", 1)[0]  # v1.0.0 segment labels
        else:
            pair = q
        prev = per_pair.get(pair)
        if prev is None or bs > prev[0]:
            per_pair[pair] = (bs, g, pid, tid)

    novel_counts: Dict[int, float] = defaultdict(float)
    known_counts: Dict[int, float] = defaultdict(float)
    assignments = {}
    species_by_pair = {}
    for pair, (bs, g, pid, tid) in per_pair.items():
        if g in novel and pid < within_species_pident:
            novel_counts[g] += 1.0
            kind = "novel"
        elif g in novel or g in known:
            known_counts[g] += 1.0
            kind = "known"
        else:
            continue
        if qname_mode != "literal":
            assignments[pair] = (kind, g)
            if kind == "known" and tid and (genus_of or {}).get(tid) == g:
                species_by_pair[pair] = tid
    return {
        "novel_counts": dict(novel_counts),
        "known_counts": dict(known_counts),
        "n_pairs_scored": len(per_pair),
        "assignments": assignments,
        "assigned_species": species_by_pair,
    }
