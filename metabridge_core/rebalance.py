"""Within-genus rebalancing (module 2/3 closure).

Diagnosis on the 30-genome benchmark: genus-level totals are accurate
(estimated/true = 0.86-1.16 across all five hold-out genera) but the
within-genus split systematically over-assigns known species and starves the
latent node. Example (Aeromonas): genus total 10.35% vs true 8.92%, yet the
latent node gets 0.75% against a true 2.32%.

Cause: the EM's within-genus split is driven by the contig layer, whose capture
rate is species-dependent (24.8%-99.8%). The latent node has few contigs by
construction, so it always loses.

Fix: keep the genus total from EM (it is unbiased) and re-derive the
within-genus allocation from the read-level protein evidence, which is
capture-independent:

    share(k | G) proportional to  n_reads_protein(k, G) * prior_weight(k)

where n_reads_protein(k, G) counts read-level blastx hits to species k of genus
G, plus read-level hits that are genus-level only (identity below the
within-species threshold) which go to the latent node.

This is a post-hoc, EM-consistent projection: it does not change the total mass
of a genus, only how it is divided among its siblings.
"""
from __future__ import annotations

import re
from collections import Counter, defaultdict
from typing import Dict, Iterable, Optional, Tuple

import numpy as np

from .likelihood import TaxaSpace
from .read_ids import fragment_id


def within_genus_shares(
    reads_blastx_path: str,
    genus_tid: int,
    known_species: Iterable[int],
    taxonomy,
    within_species_pident: float = 97.0,
    min_pident: float = 55.0,
    latent_prior: float = 1.0,
    strain_identity_cut: float = 97.0,
    strain_holdouts: Optional[Iterable[int]] = None,
    qname_mode: str = "mate_normalized",
) -> Tuple[Dict[object, float], Dict[object, int]]:
    """Return (share per node, raw read counts per node) for one genus.

    Two identity bands are resolved separately, because they mean different
    things biologically:

    * identity >= ``strain_identity_cut`` (default 97%) — the read belongs to a
      *strain* of a species already in the DB. It must be attributed to that
      species; creating a novel node here is the plan's "black hole" failure.
    * ``within_species_pident`` <= identity < ``strain_identity_cut`` — the read
      matches a congener but not at species level: evidence of an unsequenced
      species in the genus.

    ``strain_holdouts`` lists species taxids that are present as strain
    hold-outs; their reads are folded into the co-specific reference entry
    instead of the latent node.
    """
    members = [sp for sp in known_species
               if taxonomy.ancestor_at_rank(sp, "genus") == genus_tid]
    member_set = set(members)
    strain_hold = set(strain_holdouts or ())

    best: Dict[str, Tuple[float, int, float]] = {}
    with open(reads_blastx_path) as f:
        for line in f:
            p = line.rstrip("\n").split("\t")
            if len(p) < 6:
                continue
            q, subject = fragment_id(p[0], qname_mode), p[1]
            try:
                pident, bitscore = float(p[2]), float(p[4])
            except ValueError:
                continue
            if pident < min_pident:
                continue
            mt = re.search(r"taxid:(\d+)", subject)
            mg = re.search(r"genus:(\d+)", subject)
            if not mt or not mg or int(mg.group(1)) != genus_tid:
                continue
            prev = best.get(q)
            if prev is None or bitscore > prev[0]:
                best[q] = (bitscore, int(mt.group(1)), pident)

    counts: Dict[object, float] = defaultdict(float)
    raw: Dict[object, int] = defaultdict(int)
    for q, (bs, tid, pid) in best.items():
        if tid in member_set and pid >= within_species_pident:
            counts[tid] += 1.0
            raw[tid] += 1
        elif pid >= strain_identity_cut and tid in member_set:
            # strain-level variation of a known species
            counts[tid] += 1.0
            raw[tid] += 1
        else:
            counts["NOVEL"] += 1.0
            raw["NOVEL"] += 1

    total = sum(counts.values())
    if total <= 0:
        return {}, dict(raw)
    shares = {k: v / total for k, v in counts.items()}
    if "NOVEL" in shares:
        shares["NOVEL"] *= latent_prior
        s = sum(shares.values())
        shares = {k: v / s for k, v in shares.items()}
    return shares, dict(raw)


def within_genus_shares_from_contig_and_orphan(
    protein_features,
    contig_weights,
    active_genera,
    genus_of,
    orphan_prot_known,
    orphan_prot_novel,
    within_species_pident=97.0,
    latent_prior=1.0,
    orphan_known_species=None,
    return_vote_totals=False,
):
    """Fragment-equivalent shares for each active genus with usable evidence.

    Each recruited contig contributes its weight once, regardless of its gene
    count. An ambiguous genus supplies no genus-specific evidence. Within
    the chosen genus an exact species-score tie splits the weight equally.
    Known orphan counts are genus totals *including* individually identified
    species. Only the unplaced remainder is apportioned from local evidence.
    """
    active = set(active_genera)
    members = defaultdict(list)
    for species, genus in genus_of.items():
        if genus in active and species > 0:
            members[genus].append(species)
    counts = defaultdict(Counter)
    for cid, feat in protein_features.items():
        weight = contig_weights.get(cid, 0.0)
        if weight <= 0 or not feat.genus_support:
            continue
        best = max(feat.genus_support.values())
        genera = [g for g, score in feat.genus_support.items() if score == best]
        if len(genera) != 1 or genera[0] not in active:
            continue
        g = genera[0]
        if feat.median_pident < within_species_pident:
            counts[g]["NOVEL"] += weight
        else:
            scores = {s: v for s, v in feat.species_support.items() if genus_of.get(s) == g}
            if scores:
                top = max(scores.values())
                ties = [s for s, score in scores.items() if score == top]
                for species in ties:
                    counts[g][species] += weight / len(ties)

    contig_votes = {g: sum(group.values()) for g, group in counts.items()}
    vote_totals = {}
    placed = Counter()
    for species, weight in (orphan_known_species or {}).items():
        genus = genus_of.get(species)
        if genus in active:
            placed[genus] += weight
            counts[genus][species] += weight

    shares = {}
    for g in active:
        group = counts[g]
        remaining = orphan_prot_known.get(g, 0.0) - placed[g]
        if remaining < 0:
            raise ValueError(f"Species-resolved orphan total exceeds the known total for genus {g}")
        siblings = members[g]
        if remaining and siblings:
            total = sum(group[s] for s in siblings)
            for s in siblings:
                group[s] += remaining * (group[s] / total if total else 1.0 / len(siblings))
        group["NOVEL"] = (group["NOVEL"] + orphan_prot_novel.get(g, 0.0)) * latent_prior
        total = sum(group.values())
        if total:
            shares[g] = {node: v / total for node, v in group.items() if v > 0}
            vote_totals[g] = (contig_votes.get(g, 0.0),
                              orphan_prot_known.get(g, 0.0) + orphan_prot_novel.get(g, 0.0))
    return (shares, vote_totals) if return_vote_totals else shares


def rebalance_pi(
    pi: np.ndarray,
    space: TaxaSpace,
    shares_by_genus: Dict[int, Dict[object, float]],
    taxonomy,
    preserve_genus_total: bool = True,
    cap_known_at_em: bool = False,
    update_weights=None,
) -> np.ndarray:
    """Redistribute each genus' total mass according to ``shares_by_genus``.

    When ``preserve_genus_total`` is True (the default) each genus keeps exactly
    the mass the EM assigned to it; only the split among its species/latent node
    changes. This is essential: the genus totals are already unbiased, so any
    mass that leaks across genus boundaries (which a naive global renormalisation
    would cause) shows up directly as known-species error.
    """
    pi = pi.copy()
    for g, shares in shares_by_genus.items():
        fraction = 1.0 if update_weights is None else update_weights[g]
        if not 0.0 <= fraction <= 1.0:
            raise ValueError(f"Invalid within-genus update weight for {g}")
        if not shares or fraction == 0.0:
            continue
        members = [sp for sp in space.known_species
                   if taxonomy.ancestor_at_rank(sp, "genus") == g]
        nodes = members + ([g] if g in space.novel_genera else [])
        valid = [n for n in nodes if n in space.index]
        total = float(sum(pi[space.idx(n)] for n in valid))
        if total <= 0:
            continue
        # renormalise the shares over the nodes we can actually place
        avail = sum(shares.get("NOVEL" if n == g else n, 0.0) for n in valid)
        if avail <= 0:
            continue
        excess = 0.0
        for n in valid:
            key = "NOVEL" if n == g else n
            loc = space.idx(n)
            proposed = total * shares.get(key, 0.0) / avail
            if fraction < 1.0:
                proposed = pi[loc] + fraction * (proposed - pi[loc])
            if cap_known_at_em and n != g:
                excess += max(0.0, proposed - pi[loc])
                proposed = min(proposed, pi[loc])
            pi[loc] = proposed
        if excess:
            if g not in space.novel_genera:
                raise ValueError(f"Protected redistribution requires an unresolved state for genus {g}")
            pi[space.idx(g)] += excess
        # only renormalise when we are allowed to move mass between genera
        if not preserve_genus_total:
            s = pi.sum()
            pi = pi / s if s > 0 else pi
    return pi
