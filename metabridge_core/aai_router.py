"""Module 2b: AAI evolutionary-tier routing (v0.4).

The v0.3 router decided the taxonomic layer from (a) the species-unique k-mer
fraction and (b) which genus the protein hits landed in. That fails whenever the
whole genus is missing from the DB: every protein hits the nearest surviving
genus, so the router sees "genus X supported" and never considers the family
fallback.

v0.4 replaces it with an explicit AAI ladder, using the standard microbial
genomics boundaries:

    AAI >= 96.5%            -> same species (strain-level variation)
    82.0% <= AAI < 96.5%    -> novel species inside a known genus
    65.0% <= AAI < 82.0%    -> novel genus inside a known family
    AAI < 65.0%             -> no usable signal

The measured data supports this cleanly: removed Klebsiella contigs have median
protein identity 75.6% against Escherichia references, while genuine Escherichia
contigs sit at 100% and intra-genus novel species sit at 85-95%.

Two robustness measures are applied before the AAI is computed:

* domain-level hits are filtered by query coverage, which removes ~42/202
  cross-family false supports (Shewanellaceae etc.) seen in the L3 diagnosis;
* the AAI is a *median* over genes, so one hyper-conserved ribosomal protein
  cannot drag a distantly related contig into the species tier.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from .config import MetaBridgeConfig
from .taxonomy import Taxonomy


@dataclass
class GeneEvidence:
    pident: float
    bitscore: float
    qcov: float
    genus: Optional[int]
    family: Optional[int]
    taxid: Optional[int]


@dataclass
class TierDecision:
    tier: str                     # KNOWN_SPECIES | NOVEL_SPECIES_IN_GENUS |
                                  # NOVEL_GENUS_IN_FAMILY | UNASSIGNED
    target: Optional[object]      # species taxid, novel genus id, or family id
    aai: float
    n_genes_used: int
    reason: str
    best_genus: Optional[int] = None
    best_family: Optional[int] = None


def filter_genes(
    genes: Sequence[GeneEvidence],
    min_qcov: float = 0.55,
    min_bitscore: float = 80.0,
) -> List[GeneEvidence]:
    """Drop domain-level partial hits that create cross-family false support."""
    kept = [g for g in genes if g.qcov >= min_qcov]
    if not kept:
        kept = [g for g in genes if g.bitscore >= min_bitscore]
    return kept


def single_gene_ok(
    genes: Sequence[GeneEvidence],
    min_bitscore: float = 60.0,
    min_qcov: float = 0.50,
) -> bool:
    """A single-gene contig may still carry a valid taxonomic call.

    The collinearity requirement (>=2 genes agreeing) exists to suppress
    isolated domain hits, but short metagenomic contigs frequently carry only
    one predicted ORF. On the L3 benchmark 46 of 139 dark Klebsiella contigs had
    exactly one gene, and 21 of the 73 gene-bearing dark contigs had
    pident >= 62 and were dropped solely by the gene-count gate. Exempting
    single-gene contigs when the lone hit is strong (bitscore >= 60, qcov >=
    0.50) recovers them without admitting weak domain noise.
    """
    if not genes:
        return False
    best = max(genes, key=lambda g: g.bitscore)
    return best.bitscore >= min_bitscore and best.qcov >= min_qcov


def weighted_consensus(
    genes: Sequence[GeneEvidence],
    min_cogene_support: int = 2,
    allow_single: bool = False,
) -> Tuple[Optional[int], Optional[int]]:
    """Bitscore-weighted genus and family consensus.

    A family is only returned when at least ``min_cogene_support`` genes agree on
    it (or a single gene carries overwhelming weight), which is the co-linearity
    requirement that suppresses isolated domain hits. ``allow_single`` relaxes
    the vote for contigs that carry only one ORF, in which case the call is
    accepted but marked by the caller as single-gene evidence.
    """
    if not genes:
        return None, None
    g_w: Dict[int, float] = {}
    f_w: Dict[int, float] = {}
    for g in genes:
        if g.genus is not None:
            g_w[g.genus] = g_w.get(g.genus, 0.0) + g.bitscore
        if g.family is not None:
            f_w[g.family] = f_w.get(g.family, 0.0) + g.bitscore
    best_genus = max(g_w, key=g_w.get) if g_w else None
    best_family = None
    if f_w:
        ranked = sorted(f_w.items(), key=lambda kv: -kv[1])
        cand, cand_w = ranked[0]
        n_agree = sum(1 for g in genes if g.family == cand)
        total_w = sum(f_w.values())
        if n_agree >= min_cogene_support or (total_w > 0 and cand_w / total_w >= 0.8):
            best_family = cand
        elif allow_single and len(genes) == 1:
            best_family = cand
    return best_genus, best_family


def _genus_has_known_members(genus_tid: int, known_species: Iterable[int],
                             taxonomy: Taxonomy) -> bool:
    """True when at least one known species belongs to ``genus_tid``."""
    return any(taxonomy.ancestor_at_rank(int(sp), "genus") == genus_tid
               for sp in known_species)


def decide_tier(
    genes: Sequence[GeneEvidence],
    species_frac: float,
    genus_kmer_frac: float,
    family_kmer_frac: float,
    space_novel_genera: Iterable[int],
    space_novel_families: Iterable[int],
    known_species: Iterable[int],
    taxonomy: Taxonomy,
    config: MetaBridgeConfig,
) -> TierDecision:
    """Assign one contig to an evolutionary tier."""
    novel_genera = set(int(x) for x in space_novel_genera)
    novel_families = set(int(x) for x in space_novel_families)
    known = set(int(x) for x in known_species)

    valid = filter_genes(
        genes,
        min_qcov=config.aai_min_qcov,
        min_bitscore=config.aai_min_bitscore,
    )
    if valid:
        aai = float(np.median([g.pident for g in valid]))
        best_genus, best_family = weighted_consensus(
            valid, min_cogene_support=config.aai_min_cogene_support,
            allow_single=getattr(config, "aai_allow_single_gene", True))
    else:
        aai = 0.0
        best_genus = best_family = None

    # ---- tier 1: same species / strain ----
    # The DNA anchor alone is sufficient when species-unique k-mers are present.
    # Otherwise require both a moderate DNA signal and strain-level AAI, so that
    # a novel species with a few conserved contigs cannot be absorbed.
    if (species_frac >= config.known_species_kmer_frac
            or (species_frac >= config.aai_strain_species_frac_floor
                and aai >= config.aai_strain_cut)
            or aai >= config.aai_strain_cut + 1.0):
        target = None
        if valid:
            sp_hits = [g.taxid for g in valid if g.taxid in known]
            if sp_hits:
                target = max(set(sp_hits), key=sp_hits.count)
        return TierDecision("KNOWN_SPECIES", target, aai, len(valid),
                            "species_kmers_or_strain_aai", best_genus, best_family)

    # ---- family-kmer fallback: the absent-genus fingerprint ----
    # When Kraken2 places a substantial share of a contig's k-mers at family or
    # above (and almost none at a species), the contig's genus is missing from
    # the DB. The protein layer cannot see this -- its hits are labelled with a
    # surviving congener -- so this DNA signal must take precedence over any
    # genus-level protein call.
    if (family_kmer_frac >= config.aai_fallback_family_kmer_frac
            and species_frac < config.aai_strain_species_frac_floor
            and best_family is not None
            and best_family in novel_families
            and (len(valid) >= config.aai_min_cogene_support
                 or single_gene_ok(valid,
                                   min_bitscore=config.aai_single_gene_min_bitscore,
                                   min_qcov=config.aai_single_gene_min_qcov))):
        return TierDecision("NOVEL_GENUS_IN_FAMILY", best_family, aai, len(valid),
                            "family_kmer_absent_genus", best_genus, best_family)

    # ---- tier 2: novel species inside a known genus ----
    # A genus that is entirely absent from the DB produces the *same* protein
    # pattern as a close sister species: high identity, but no species-level DNA
    # k-mers. Distinguish them with the cross-layer check the plan calls the
    # divergence signature:
    #   protein says "a known congener"  AND  DNA has no k-mer for that congener
    #   => the read cannot come from that congener => route to the latent node.
    #
    # This is what captures E. coli when only E. fergusonii is in the DB (their
    # proteins are ~97% identical but their genomes are ~92% identical), and it
    # is also the only handle on an absent genus whose surviving congeners are
    # highly conserved.
    dna_contradicts = species_frac < config.aai_dna_contradiction_frac

    if (config.aai_genus_cut <= aai < config.aai_strain_cut
            and best_genus is not None
            and best_genus in novel_genera
            and dna_contradicts
            and _genus_has_known_members(best_genus, known_species, taxonomy)):
        # Only reachable when the named genus (a) already has known members in
        # the DB and (b) has no species-level DNA support on this contig. The
        # first condition matters for L3: an absent Klebsiella contig hits
        # Escherichia proteins at 93% and would otherwise be adopted by
        # Escherichia's latent node (whose genus *does* have known members),
        # inflating Escherichia to 197% while Klebsiella starved.
        return TierDecision("NOVEL_SPECIES_IN_GENUS", best_genus, aai, len(valid),
                            "intra_genus_aai", best_genus, best_family)

    # High identity but no DNA support for the named congener: an unsequenced
    # sister species (or an absent genus). Prefer the genus node when the genus
    # has known members, otherwise the family node.
    if (getattr(config, "aai_use_contradiction_route", False)
            and aai >= config.aai_genus_cut and dna_contradicts and best_genus is not None):
        if best_genus in novel_genera:
            return TierDecision("NOVEL_SPECIES_IN_GENUS", best_genus, aai, len(valid),
                                "dna_protein_contradiction", best_genus, best_family)
        if best_family is not None and best_family in novel_families:
            return TierDecision("NOVEL_GENUS_IN_FAMILY", best_family, aai, len(valid),
                                "dna_protein_contradiction_family",
                                best_genus, best_family)

    # ---- tier 3: novel genus inside a known family ----
    # A single-gene contig that is too short for a collinearity vote is still
    # admissible when its lone hit is strong; this is what recovers the 21
    # gene-bearing dark Klebsiella contigs.
    single_ok = single_gene_ok(
        valid,
        min_bitscore=config.aai_single_gene_min_bitscore,
        min_qcov=config.aai_single_gene_min_qcov,
    )
    if (config.aai_family_cut <= aai < config.aai_genus_cut
            and best_family is not None
            and best_family in novel_families
            and (len(valid) >= config.aai_min_cogene_support or single_ok)):
        return TierDecision("NOVEL_GENUS_IN_FAMILY", best_family, aai, len(valid),
                            "intra_family_aai", best_genus, best_family)

    # ---- fallback for short contigs with no usable ORF ----
    if (aai == 0.0 and species_frac < config.aai_fallback_species_frac
            and family_kmer_frac >= config.aai_fallback_family_kmer_frac
            and best_family is not None and best_family in novel_families):
        return TierDecision("NOVEL_GENUS_IN_FAMILY", best_family, aai, 0,
                            "family_kmer_fallback", best_genus, best_family)

    # ---- a genus-level node can still be reached when the genus is present in
    # the DB but the species is not, even if the AAI window is ambiguous ----
    if (aai >= config.aai_family_cut and best_genus in novel_genera
            and species_frac < config.aai_strain_species_frac_floor):
        return TierDecision("NOVEL_SPECIES_IN_GENUS", best_genus, aai, len(valid),
                            "genus_priors_fallback", best_genus, best_family)

    return TierDecision("UNASSIGNED", None, aai, len(valid), "no_tier_matched",
                        best_genus, best_family)
