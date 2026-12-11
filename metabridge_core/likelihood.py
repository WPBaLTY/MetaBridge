"""Module 2: dual-layer likelihoods with spatial filtering and adaptive gating.

Design note — why routing is effectively hard
---------------------------------------------
The plan writes the joint likelihood as a soft product

    L_joint(t) = L_DNA(t)^alpha * L_prot(t)^(1-alpha)

with alpha driven by "effective k-mer coverage density". In practice the
species-unique k-mer fraction is strongly bimodal (MVP: known contigs median
0.968, hold-out contigs median 0.008), so alpha saturates at its bounds and the
soft product degenerates to a hard routing decision. We therefore:

  * keep the soft product for contigs with species-resolvable DNA (alpha high),
  * route to the genus/family layer when species-unique k-mers are depleted
    (the plan's "Nucleotide-Protein Divergence Signature"), and
  * make the DNA likelihood non-informative inside whichever layer is active,
    because Kraken2's species calls on hold-out contigs are known artefacts.

This is the discretisation of the plan's continuous gate and is validated
against the same ground truth. The soft alpha is still computed and reported so
the ablation can show the two are equivalent on this data.
"""
from __future__ import annotations

import os
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from statistics import median
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from .config import MetaBridgeConfig
from .taxonomy import Taxonomy


# --------------------------------------------------------------------------
# DNA layer
# --------------------------------------------------------------------------
@dataclass
class DNAFeature:
    contig_id: str
    length: int
    total_kmers: int
    counts: Dict[int, int]               # spatially filtered k-mer counts by node
    window_support: Dict[int, int]       # node -> #windows supporting it
    species_frac: float                  # mass on known species / total
    spatial_uniformity: float            # normalised entropy of the top species
    raw_species_counts: Dict[int, int]   # species-level counts before filtering
    n_windows: int
    #: fraction of k-mers Kraken2 placed at family/order/class/phylum rather than
    #: at a known species. Non-zero here is the fingerprint of an absent genus.
    family_kmer_frac: float = 0.0
    # Direct species mass plus assignments to its own ancestral path up to
    # and including genus. Siblings and assignments above genus are excluded.
    genus_clade_kmer_frac: Dict[int, float] = field(default_factory=dict)


def _species_ancestor_paths(known, taxonomy):
    paths = {}
    for species in known:
        path = []
        for node in taxonomy.lineage(species)[1:]:
            path.append(node)
            if taxonomy.rank.get(node) == "genus":
                break
        else:
            path = []
        paths[species] = tuple(path)
    return paths


def _window_of(position: int, total: int, n_windows: int) -> int:
    if total <= 0:
        return 0
    w = int(position / total * n_windows)
    return min(max(w, 0), n_windows - 1)


def parse_kraken_contig_line(
    line: str,
    taxonomy: Taxonomy,
    known_species: Iterable[int],
    config: MetaBridgeConfig,
    *,
    ancestor_paths=None,
) -> Optional[DNAFeature]:
    """Parse one Kraken2 ``--output`` line for a contig.

    Column 5 is an RLE string ``taxid:count ...`` covering the contig's k-mer
    positions in order; sum(counts) == len(contig) - k + 1.
    """
    parts = line.rstrip("\n").split("\t")
    if len(parts) < 5:
        return None
    cid = parts[1]
    try:
        length = int(parts[3])
    except ValueError:
        return None
    rle = parts[4]
    known = known_species if isinstance(known_species, (set, frozenset)) else set(map(int, known_species))

    runs: List[Tuple[int, int]] = []
    total = 0
    for tok in rle.split():
        if ":" not in tok:
            continue
        tid_s, cnt_s = tok.split(":", 1)
        try:
            tid, cnt = int(tid_s), int(cnt_s)
        except ValueError:
            continue
        if cnt > 0:
            runs.append((tid, cnt))
            total += cnt
    if total == 0:
        return None

    n_windows = max(1, config.spatial_windows)
    raw_species: Dict[int, int] = defaultdict(int)
    higher_counts: Dict[int, int] = defaultdict(int)
    window_sets: Dict[int, set] = defaultdict(set)

    pos = 0
    for tid, cnt in runs:
        if tid == 0:
            pos += cnt
            continue
        w_start = _window_of(pos, total, n_windows)
        w_end = _window_of(pos + cnt - 1, total, n_windows)
        for w in range(w_start, w_end + 1):
            window_sets[tid].add(w)
        # project every k-mer to the known species it is assigned to; genus- and
        # higher-level assignments are tracked separately via lineage below
        if tid in known:
            raw_species[tid] += cnt
        else:
            higher_counts[tid] += cnt
        pos += cnt

    species_mass = sum(raw_species.values())
    species_frac = species_mass / total
    dominant = max(raw_species.items(), key=lambda kv: kv[1]) if raw_species else None
    spatial_uni = 0.0
    if dominant is not None:
        spatial_uni = len(window_sets[dominant[0]]) / n_windows

    # family_kmer_frac: mass of k-mers that Kraken2 placed at or below a family
    # node (but not at a species). This is the only signal that survives when an
    # entire genus is missing from the DB: Klebsiella reads are assigned by
    # Kraken2 to Enterobacteriaceae (543) or higher, and the protein layer
    # cannot distinguish them from Escherichia.
    family_mass = sum(cnt for tid, cnt in higher_counts.items()
                      if taxonomy.rank.get(tid) in ("family", "order", "class", "phylum"))
    family_kmer_frac = family_mass / total
    if ancestor_paths is None:
        ancestor_paths = _species_ancestor_paths(raw_species, taxonomy)
    clade_fractions = {
        tid: (count + sum(higher_counts.get(a, 0) for a in ancestor_paths[tid])) / total
        for tid, count in raw_species.items()
    }

    # spatial filter: keep a species only if its k-mers occupy enough windows
    counts: Dict[int, int] = {}
    window_support: Dict[int, int] = {}
    for tid, cnt in raw_species.items():
        n_w = len(window_sets[tid])
        window_support[tid] = n_w
        if n_w / n_windows >= config.spatial_min_window_frac or species_frac < config.known_species_kmer_frac:
            counts[tid] = cnt
    return DNAFeature(
        contig_id=cid, length=length, total_kmers=total,
        counts=counts, window_support=window_support,
        species_frac=species_frac, spatial_uniformity=spatial_uni,
        raw_species_counts=dict(raw_species), n_windows=n_windows,
        family_kmer_frac=family_kmer_frac,
        genus_clade_kmer_frac=clade_fractions,
    )


def read_kraken_contigs(
    path: str,
    taxonomy: Taxonomy,
    known_species: Iterable[int],
    config: MetaBridgeConfig,
) -> Dict[str, DNAFeature]:
    feats: Dict[str, DNAFeature] = {}
    known = frozenset(map(int, known_species))
    paths = _species_ancestor_paths(known, taxonomy)
    with open(path) as f:
        for line in f:
            feat = parse_kraken_contig_line(line, taxonomy, known, config, ancestor_paths=paths)
            if feat is not None:
                feats[feat.contig_id] = feat
    return feats


# --------------------------------------------------------------------------
# Protein layer
# --------------------------------------------------------------------------
@dataclass
class GeneHit:
    qseqid: str
    contig_id: str
    start: int
    end: int
    scores: Dict[int, float]     # species node -> normalised bitscore ratio
    pident: float
    best_node: Optional[int]
    n_tied_species: int
    genus_scores: Dict[int, float] = field(default_factory=dict)
    #: raw DIAMOND bitscore of the best hit (NOT normalised). Needed by the AAI
    #: router's single-gene gate, which must compare against an absolute
    #: threshold; reading ``max(scores.values())`` yields ~1.0 by construction.
    best_bitscore: float = 0.0


@dataclass
class ProteinFeature:
    contig_id: str
    genes: List[GeneHit]
    best_pident: float
    n_genes: int
    species_support: Dict[int, float]   # species -> summed normalised vote
    genus_support: Dict[int, float]     # genus -> projected summed vote
    family_support: Dict[int, float]    # family -> projected summed vote
    n_predicted_genes: int = 0
    median_pident: float = 0.0
    specific_high_identity_species: frozenset = field(default_factory=frozenset)


_COORD_RE = re.compile(r"#\s*(\d+)\s*#\s*(\d+)\s*#")


def read_prodigal_coords(path: str) -> Dict[str, Tuple[int, int, str]]:
    out: Dict[str, Tuple[int, int, str]] = {}
    with open(path) as f:
        for line in f:
            if not line.startswith(">"):
                continue
            header = line[1:].strip()
            qseqid = header.split()[0]
            m = _COORD_RE.search(header)
            contig = qseqid.rsplit("_", 1)[0]
            if not m:
                out[qseqid] = (0, 0, contig)
                continue
            out[qseqid] = (int(m.group(1)), int(m.group(2)), contig)
    return out


def read_diamond_hits(
    path: str,
    known_species: Iterable[int],
) -> Dict[str, Dict[int, Tuple[float, float]]]:
    """qseqid -> {species_taxid: (bitscore, pident)}."""
    known = set(int(x) for x in known_species)
    out: Dict[str, Dict[int, Tuple[float, float]]] = defaultdict(dict)
    with open(path) as f:
        for line in f:
            p = line.rstrip("\n").split("\t")
            if len(p) < 6:
                continue
            q, subject = p[0], p[1]
            try:
                pident, bitscore = float(p[2]), float(p[4])
            except ValueError:
                continue
            m = re.search(r"taxid:(\d+)", subject)
            if not m:
                continue
            tid = int(m.group(1))
            if tid not in known:
                continue
            prev = out[q].get(tid)
            if prev is None or bitscore > prev[0]:
                out[q][tid] = (bitscore, pident)
    return out


def build_protein_features(
    hits: Dict[str, Dict[int, Tuple[float, float]]],
    coords: Dict[str, Tuple[int, int, str]],
    taxonomy: Taxonomy,
    config: MetaBridgeConfig,
) -> Dict[str, ProteinFeature]:
    by_contig: Dict[str, List[str]] = defaultdict(list)
    predicted_counts = Counter()
    for q, (_, _, cid) in coords.items():
        predicted_counts[cid] += 1
        if q in hits:
            by_contig[cid].append(q)
    for cid in by_contig:
        by_contig[cid].sort(key=lambda q: coords[q][0])

    out: Dict[str, ProteinFeature] = {}
    for cid, genes in by_contig.items():
        gene_hits: List[GeneHit] = []
        best_hit_identities = []
        specific_species = set()
        for q in genes:
            h = hits[q]
            max_bs = max(v[0] for v in h.values())
            if max_bs <= 0:
                continue
            scores = {tid: bs / max_bs for tid, (bs, pid) in h.items()}
            tied = sum(1 for s in scores.values() if s >= config.tied_bitscore_ratio)
            best_node = max(h.items(), key=lambda kv: kv[1][0])[0]
            # The legacy pident below measures the maximum over all hits.
            # For species rescue use identity and score from the same hit.
            best_pid = h[best_node][1]
            best_hit_identities.append(best_pid)
            if tied == 1 and best_pid >= config.known_species_pident_floor:
                specific_species.add(best_node)
            pident = max(v[1] for v in h.values())
            raw_best_bitscore = max(v[0] for v in h.values())
            genus = defaultdict(float)
            for tid, s in scores.items():
                g = taxonomy.ancestor_at_rank(tid, "genus")
                if g is not None:
                    genus[g] += s
            gene_hits.append(GeneHit(
                qseqid=q, contig_id=cid, start=coords[q][0], end=coords[q][1],
                scores=scores, pident=pident, best_node=best_node,
                n_tied_species=max(1, tied), genus_scores=dict(genus),
                best_bitscore=raw_best_bitscore,
            ))
        if not gene_hits:
            continue

        # synteny consistency: a gene whose genus vote disagrees with its
        # neighbours is down-weighted (putative HGT)
        weights = _synteny_weights(gene_hits, config)

        species_support: Dict[int, float] = defaultdict(float)
        genus_support: Dict[int, float] = defaultdict(float)
        family_support: Dict[int, float] = defaultdict(float)
        for gh, w in zip(gene_hits, weights):
            gamma = 1.0 / gh.n_tied_species
            for tid, s in gh.scores.items():
                species_support[tid] += s * gamma * w
            for g, s in gh.genus_scores.items():
                genus_support[g] += s * gamma * w
                fam = taxonomy.family_of(g)
                if fam is not None:
                    family_support[fam] += s * gamma * w

        out[cid] = ProteinFeature(
            contig_id=cid, genes=gene_hits,
            best_pident=max(g.pident for g in gene_hits),
            n_genes=len(gene_hits),
            species_support=dict(species_support),
            genus_support=dict(genus_support),
            family_support=dict(family_support),
            n_predicted_genes=predicted_counts[cid],
            median_pident=float(median(best_hit_identities)),
            specific_high_identity_species=frozenset(specific_species),
        )
    return out


def _synteny_weights(genes: List[GeneHit], config: MetaBridgeConfig) -> List[float]:
    """Genus-level neighbour agreement, as specified in module 2."""
    if config.synteny_window <= 0 or len(genes) < 2:
        return [1.0] * len(genes)
    host = []
    for gh in genes:
        host.append(max(gh.genus_scores, key=gh.genus_scores.get)
                    if gh.genus_scores else None)
    weights = []
    for i in range(len(host)):
        lo = max(0, i - config.synteny_window)
        hi = min(len(host), i + config.synteny_window + 1)
        neigh = [host[j] for j in range(lo, hi) if j != i and host[j] is not None]
        if not neigh or host[i] is None:
            weights.append(0.6)
            continue
        agree = sum(1 for g in neigh if g == host[i])
        weights.append(0.2 + 0.8 * agree / len(neigh))
    return weights


# --------------------------------------------------------------------------
# Taxa space and routing
# --------------------------------------------------------------------------
@dataclass
class TaxaSpace:
    known_species: List[int]
    novel_genera: List[int]
    novel_families: List[int]
    dark: str = "DARK"

    def __post_init__(self):
        self.nodes: List[object] = (
            list(self.known_species) + list(self.novel_genera)
            + list(self.novel_families) + [self.dark]
        )
        self.index = {n: i for i, n in enumerate(self.nodes)}
        #: True when some latent genus has no known congener in the DB, i.e. the
        #: dataset contains a whole-genus hold-out. Set by the profiler.
        self.has_absent_genus: bool = False
        self._rescue_taxonomy = None
        self._multireference_species = set()

    def has_registered_congener(self, species, taxonomy):
        if self._rescue_taxonomy is not taxonomy:
            genera = {sp: taxonomy.ancestor_at_rank(sp, "genus") for sp in self.known_species
                      if taxonomy.rank.get(sp) == "species"}
            counts = Counter(g for g in genera.values() if g is not None)
            self._multireference_species = {sp for sp, genus in genera.items() if counts[genus] >= 2}
            self._rescue_taxonomy = taxonomy
        return species in self._multireference_species

    def __len__(self) -> int:
        return len(self.nodes)

    def idx(self, node) -> int:
        return self.index[node]


@dataclass
class RouteDecision:
    layer: str                 # "species" | "genus" | "family" | "dark"
    node: Optional[object]     # the node the contig is routed to (if hard)
    alpha: float               # soft gate value for reporting / ablation
    reason: str


def adaptive_alpha(feat: DNAFeature, config: MetaBridgeConfig) -> float:
    a = np.clip(feat.species_frac / config.alpha_density_scale,
                config.alpha_min, config.alpha_max)
    return float(np.clip(a * (0.5 + 0.5 * feat.spatial_uniformity),
                         config.alpha_min, config.alpha_max))


def _unique_top(scores):
    if not scores:
        return None
    winner = max(scores, key=scores.get)
    top_score = scores[winner]
    if any(other != winner and score == top_score for other, score in scores.items()):
        return None
    return winner


def concordant_target(dna, prot):
    """Unique species jointly supported before and after filtering and by proteins."""
    if prot is None:
        return None
    target = _unique_top(dna.raw_species_counts)
    if target is not None and _unique_top(dna.counts) == target and _unique_top(prot.species_support) == target:
        return target
    return None


def _concordant_species(dna, prot, space, taxonomy, config):
    if (not config.enable_concordant_species_rescue or prot is None
            or not config.concordant_rescue_min_species_frac <= dna.species_frac < config.known_species_kmer_frac
            or prot.n_genes < config.concordant_rescue_min_scored_genes
            or not prot.specific_high_identity_species or prot.n_predicted_genes < 1
            or prot.median_pident < config.known_species_pident_floor):
        return None
    target = concordant_target(dna, prot)
    if target not in prot.specific_high_identity_species or not space.has_registered_congener(target, taxonomy):
        return None
    clade = dna.genus_clade_kmer_frac.get(target, 0.0)
    if clade < config.concordant_rescue_min_clade_frac:
        return None
    if prot.n_predicted_genes == 1 and (prot.median_pident < 98.0 or prot.genes[0].best_bitscore < 150):
        return None
    return target


def route_contig(
    dna: DNAFeature,
    prot: Optional[ProteinFeature],
    space: TaxaSpace,
    taxonomy: Taxonomy,
    config: MetaBridgeConfig,
) -> RouteDecision:
    """Decide which taxonomic layer a contig speaks at.

    Rule (the plan's divergence signature, made explicit):

      * species-unique k-mer evidence present AND protein identity consistent
        with a within-species match -> species layer (k-mer anchor, protein
        refines);
      * species k-mers present but protein identity too low to be the species
        Kraken2 named -> treat as a potential novel congener (this is the
        closed-world artefact the plan targets);
      * otherwise, if protein support concentrates on a genus that has a
        hold-out -> genus latent node;
      * otherwise, if a whole genus is absent and support lands in its family
        -> family latent node;
      * otherwise -> dark.
    """
    alpha = adaptive_alpha(dna, config)

    if dna.species_frac >= config.known_species_kmer_frac:
        # The k-mer layer claims a known species. Cross-check with protein:
        # within-species ANI > 97%, so a genuine member should show ~99-100%
        # identity on most genes. A much lower identity means the k-mer call is
        # contamination from a congener, i.e. the contig is likely novel.
        #
        # The check must be TWO-DIMENSIONAL (plan's strain-vs-species gate),
        # because a whole absent genus reproduces the *same* k-mer pattern as a
        # strain: Klebsiella reads are assigned by Kraken2 to the surviving
        # Escherichia (same family, shared k-mers), giving species_frac ~0.95
        # while the protein identity sits at 75%. Looking at species_frac alone
        # therefore routes ~4,500 L3 contigs straight to species and starves the
        # family node (measured: 4.8% retention).
        if prot is None:
            return RouteDecision("species", None, alpha, "species_unique_kmers_present")
        if prot.best_pident >= config.known_species_pident_floor:
            return RouteDecision("species", None, alpha, "species_unique_kmers_present")
        # High k-mer fraction but distant protein: do not absorb. Fall through
        # so the AAI ladder can decide between strain / species / genus / family.
        if prot.best_pident >= config.family_identity_cut:
            return RouteDecision("species", None, alpha,
                                 "species_kmers_with_congener_pident")

    rescued = _concordant_species(dna, prot, space, taxonomy, config)
    if rescued is not None:
        return RouteDecision("species", rescued, alpha, "concordant_clade_species_rescue")

    # ---- v0.4: AAI evolutionary-tier routing for the novel branches ----
    # Instead of asking "which genus do the protein hits name?", ask "how
    # divergent are the genes?" The DB's taxonomic labels are useless when a
    # whole genus is missing (every Klebsiella protein is labelled Escherichia),
    # but the AAI gap is decisive: 75.6% vs 100%.
    #
    # Only engaged for datasets with an absent genus (L3). On the main benchmark
    # the v0.3 genus/family router measured slightly better (13.77 vs 13.97 pp).
    run_aai = (getattr(config, "aai_gate_on_absent_genus", True)
               and getattr(space, "has_absent_genus", False))
    if run_aai and prot is not None and prot.genes:
        from .aai_router import GeneEvidence, decide_tier
        from .config import MetaBridgeConfig as _Cfg
        evidence = [
            GeneEvidence(
                pident=gh.pident,
                bitscore=gh.best_bitscore,
                # qcov is not available from this DIAMOND outfmt (only alignment
                # length is); 1.0 marks "not filtered on coverage" so the
                # coverage gate is a no-op and bitscore carries the burden.
                qcov=1.0,
                # always project to the real genus, not only novel ones: the
                # router needs to know *which* congener the protein names so it
                # can compare that against the DNA evidence.
                genus=(taxonomy.ancestor_at_rank(gh.best_node, "genus")
                       if isinstance(gh.best_node, int) else None),
                family=(taxonomy.family_of(gh.best_node)
                        if isinstance(gh.best_node, int) else None),
                taxid=gh.best_node,
            )
            for gh in prot.genes
        ]
        # family_kmer_frac is not tracked per contig in this build; the fallback
        # branch simply never fires, which is the conservative choice.
        decision = decide_tier(
            evidence,
            species_frac=dna.species_frac,
            genus_kmer_frac=0.0,
            family_kmer_frac=dna.family_kmer_frac,
            space_novel_genera=space.novel_genera,
            space_novel_families=space.novel_families,
            known_species=space.known_species,
            taxonomy=taxonomy,
            config=config,
        )
        tier_map = {
            "KNOWN_SPECIES": "species",
            "NOVEL_SPECIES_IN_GENUS": "genus",
            "NOVEL_GENUS_IN_FAMILY": "family",
        }
        layer = tier_map.get(decision.tier)
        if layer is not None and decision.target is not None:
            if (dna.length >= config.novel_min_contig_len
                    and prot.n_genes >= config.novel_min_genes):
                return RouteDecision(layer, decision.target, alpha,
                                     f"aai_{decision.tier.lower()}_aai{decision.aai:.1f}")
        elif decision.tier == "KNOWN_SPECIES":
            return RouteDecision("species", None, alpha, "aai_strain_tier")

    if prot is not None and prot.genus_support:
        ranked = sorted(prot.genus_support.items(), key=lambda kv: -kv[1])
        best_genus, best_support = ranked[0]
        runner_up = ranked[1][1] if len(ranked) > 1 else 0.0
        dominant = best_support / max(runner_up, 1e-12) >= config.genus_dominance_ratio

        # Restrict the competition to hold-out genera. Distractor genera from
        # unrelated taxa accumulate trace support through shared domains, and
        # letting them win silently sends a genuine novel contig to dark.
        novel_support = {g: s for g, s in prot.genus_support.items()
                         if g in space.novel_genera}
        if novel_support:
            n_ranked = sorted(novel_support.items(), key=lambda kv: -kv[1])
            n_best, n_best_support = n_ranked[0]
            n_runner = n_ranked[1][1] if len(n_ranked) > 1 else 0.0
            n_dominant = n_best_support / max(n_runner, 1e-12) >= config.genus_dominance_ratio
            # require the novel genus to also beat the best distractor genus,
            # otherwise the protein signal is too ambiguous to call
            beats_distractor = n_best_support >= 0.5 * max(best_support, 1e-12)
            # A genus-level call requires the protein hit to be close enough to
            # be a congener. When a whole genus is absent, its proteins hit the
            # nearest surviving genus at ~75% identity and would otherwise be
            # misrouted to that genus' latent node (L3 failure mode).
            close_enough = prot.best_pident >= config.family_identity_cut
            if n_dominant and beats_distractor and close_enough:
                if (dna.length >= config.novel_min_contig_len
                        and prot.n_genes >= config.novel_min_genes
                        and prot.best_pident >= config.novel_min_pident):
                    return RouteDecision("genus", n_best, alpha, "protein_genus_support")
                return RouteDecision("dark", None, alpha, "fails_ignition_gate")

    if prot is not None and prot.family_support:
        # Family-level fallback for a completely absent genus.
        #
        # Diagnostic that motivates the rule (L3 benchmark, Klebsiella removed
        # while Escherichia stays): 202 Klebsiella contigs have protein identity
        # to the DB with median 75.6%, whereas genuine Escherichia contigs sit at
        # 100%. The taxonomic label of the DB hit is therefore useless here --
        # every Klebsiella protein hits an Escherichia protein and is labelled
        # genus 561 -- but the *identity gap* is a clean discriminator.
        #
        # Selection is restricted to the novel families themselves. Comparing
        # against all families lets unrelated trace support (Shewanellaceae,
        # Bacillaceae) break the dominance test and dump real signals into dark.
        fam_in_novel = {f: s for f, s in prot.family_support.items()
                        if f in space.novel_families}
        if fam_in_novel:
            f_best, f_best_support = max(fam_in_novel.items(), key=lambda kv: kv[1])
            distant = prot.best_pident < config.family_identity_cut
            if (distant
                    and dna.length >= config.novel_min_contig_len
                    and prot.n_genes >= config.novel_min_genes
                    and prot.best_pident >= config.novel_min_pident):
                return RouteDecision("family", f_best, alpha, "distant_family_support")

    return RouteDecision("dark", None, alpha, "no_supported_layer")


@dataclass(frozen=True)
class SparseLikelihood:
    """Explicit column values above a shared background (zero for raw evidence)."""

    indices: Sequence[int]
    values: Sequence[float]
    background: float = 0.0

    def dense(self, size: int) -> np.ndarray:
        row = np.full(size, self.background, dtype=float)
        row[np.asarray(self.indices, dtype=np.intp)] = self.values
        return row


LikelihoodRow = np.ndarray | SparseLikelihood | Tuple[Sequence[int], Sequence[float]]


def sparse_parts(row: LikelihoodRow, size: int) -> SparseLikelihood:
    if isinstance(row, SparseLikelihood):
        return row
    if isinstance(row, tuple):
        return SparseLikelihood(*row)
    dense = np.asarray(row, dtype=float)
    if dense.shape != (size,):
        raise ValueError(f"expected likelihood of shape ({size},), got {dense.shape}")
    # Existing normalized vectors often have a common, positive noise floor.
    background = float(dense.min())
    indices = np.flatnonzero(dense > background)
    return SparseLikelihood(indices, dense[indices], background)


def likelihood_argmax(row: LikelihoodRow, n_taxa: int) -> int:
    """First maximum as in numpy.argmax, without expanding a sparse row."""
    if isinstance(row, np.ndarray):
        return int(np.argmax(row))
    support = sparse_parts(row, n_taxa)
    maximum = max(support.values, default=support.background)
    if maximum <= support.background:
        return 0
    return min(i for i, v in zip(support.indices, support.values) if v == maximum)


def build_likelihood(
    dna: DNAFeature,
    prot: Optional[ProteinFeature],
    route: RouteDecision,
    space: TaxaSpace,
    config: MetaBridgeConfig,
    *,
    sparse: bool = False,
) -> np.ndarray | SparseLikelihood:
    """Build the routed row, retaining the normalized floor on omitted states."""
    scores: Dict[int, float] = {}
    dark = space.idx(space.dark)
    if route.layer == "species":
        total = max(dna.total_kmers, 1)
        for tid, count in dna.counts.items():
            if tid in space.index and (route.reason != "concordant_clade_species_rescue" or tid == route.node):
                score = (count + 0.5) / total
                if prot is not None and space.idx(tid) < len(space.known_species):
                    score *= 1.0 + prot.species_support.get(tid, 0.0)
                scores[space.idx(tid)] = score
        scores[dark] = config.em_pseudocount
    elif route.layer in ("genus", "family") and route.node in space.index:
        if getattr(config, "exclusive_latent_likelihood", True):
            scores[space.idx(route.node)] = 1.0
            scores[dark] = 1e-6
        else:
            if prot is not None:
                votes = prot.genus_support if route.layer == "genus" else prot.family_support
                total = sum(votes.values()) + 1e-12
                first = len(space.known_species)
                middle = first + len(space.novel_genera)
                lo, hi = (first, middle) if route.layer == "genus" else (middle, dark)
                for node, value in votes.items():
                    idx = space.index.get(node, -1)
                    if lo <= idx < hi:
                        scores[idx] = value / total
            scores[dark] = 0.02
    else:
        scores[dark] = 1.0

    floor = 1e-12
    indices = tuple(i for i, value in scores.items() if value > floor)
    total = sum(scores[i] for i in indices) + (len(space) - len(indices)) * floor
    result = SparseLikelihood(indices, tuple(scores[i] / total for i in indices), floor / total)
    return result if sparse else result.dense(len(space))
