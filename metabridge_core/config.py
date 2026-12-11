"""Configuration for MetaBridge-Core.

Every threshold that the plan leaves qualitative is exposed here with the
empirically calibrated default from the MVP phase documented next to it.
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Optional


@dataclass
class MetaBridgeConfig:
    # ---- open-world gating ----
    # species-level k-mer fraction above which a contig is treated as a known
    # species. MVP measured known-contig median 0.968 vs novel 0.008, so 0.5 is
    # comfortably inside the gap (sensitivity tested at 0.3 / 0.5 / 0.7).
    known_species_kmer_frac: float = 0.50

    # minimum protein identity for a contig to be allowed to *ignite* a novel
    # node. The plan uses 75%; MVP showed this drops 35% of S. algae contigs,
    # so the default is lowered and the fallback is genus-level DNA support.
    novel_min_pident: float = 65.0
    # a contig must be at least this long and carry this many genes before it
    # may instantiate a novel node (plan's "reef 2": contigs only, never orphans).
    # The plan says 1.5 kb / 2 genes; at 2M reads over 30 genomes the MEGAHIT N50
    # is ~1-2 kb, so 1.5 kb would discard most genuine novel contigs. 1 kb / 1
    # gene is the calibrated value; both are exposed for the sensitivity sweep.
    novel_min_contig_len: int = 1000
    novel_min_genes: int = 1

    # dominance ratio: the top genus' protein support must exceed this multiple
    # of the runner-up before the contig is routed to a genus latent node.
    # Using a raw share-of-total is unstable because dozens of genera carry
    # trace support from shared domains.
    genus_dominance_ratio: float = 1.5

    # a contig whose Kraken2 species fraction is high is normally treated as a
    # known species. That call is an artefact when the true species is absent:
    # the contaminating species is a congener, so protein identity stays below
    # the within-species threshold. Contigs with species_frac >= threshold but
    # protein identity below this value are re-examined as potential novel.
    known_species_pident_floor: float = 97.0

    # ---- spatial consistency filter ----
    # number of windows a contig is split into for the entropy-based
    # spatial uniformity test
    spatial_windows: int = 10
    # a taxon must appear in at least this fraction of windows to be kept;
    # suppresses one-off local k-mer collisions (rRNA, transposases)
    spatial_min_window_frac: float = 0.25

    # ---- adaptive gating ----
    # k-mer density at which the DNA stream is fully trusted
    alpha_density_scale: float = 0.15
    alpha_min: float = 0.10
    alpha_max: float = 0.95

    # ---- protein layer ----
    # bitscore ratio within which two hits are considered tied (conservation)
    tied_bitscore_ratio: float = 0.95
    # pident above which a gene set is "conserved" for module 4 evaluation
    conserved_min_pident: float = 95.0
    # beta sharpening for the protein softmax over taxa
    protein_beta: float = 2.0

    # ---- EM ----
    em_max_iter: int = 500
    em_tol: float = 1e-9
    em_pseudocount: float = 1e-8
    # abundance floor for taxa that never receive evidence
    pi_floor: float = 1e-6
    # family-level latent node is instantiated only if genus-level mass is
    # below this fraction (i.e. no single genus explains it)
    family_node_min_mass: float = 0.0

    # ---- length correction ----
    # effective length = genome length * this factor (mappability)
    effective_length_factor: float = 1.0
    # Whether to divide the M-step by the genome's effective length.
    #
    # DEFAULT OFF, contrary to the plan. Reason: the observation weight c_n is
    # already proportional to genome length (a longer genome yields more reads
    # at equal relative abundance), so dividing by L_t corrects twice. Measured
    # on the 30-genome benchmark this inflated S. pneumoniae and S. pyogenes by
    # 1.9-2.3x and drove K. oxytoca to 0.16x of its true abundance. Turn on only
    # if c_n is a uniform per-species count rather than a read count.
    length_correction: bool = False

    # orphan stream
    # species-assigned orphan reads only create abundance mass; they never
    # instantiate novel nodes (plan reef 2)
    orphan_weight_scale: float = 1.0
    # minimum protein identity for a blastx orphan hit to be trusted as genus
    # evidence. Read-length ORFs are short, so this is deliberately permissive;
    # the genus call is validated against the activated-node whitelist.
    orphan_min_pident: float = 55.0
    # Weight applied to the blastx-rescued orphan evidence. Calibrated on the
    # 30-genome benchmark. 1.0 is the locked default: it gives the best novel
    # recall (5/5, novel L1 1.96 pp) with known-species L1 13.77 pp. Setting it
    # to 0 keeps 5/5 recall but worsens known L1 to 19.46 pp; fully disabling
    # the orphan stream (min_pident 101) improves BC to 0.055 but abandons the
    # plan's core orphan-stream requirement.
    orphan_protein_scale: float = 1.0

    # ---- read-level protein prior (known-species layer) ----
    # Contig-only evidence cannot separate congeneric species. A read-level
    # translated search can, and on the 30-genome benchmark it cuts known-species
    # L1 from 33 pp to ~11 pp. Its total mass is set as a fraction of the contig
    # stream so that the full observation set still sums to 1M pairs -- without
    # that cap the prior dilutes the novel-node share and re-creates the
    # closed-world bias.
    use_read_protein_prior: bool = True
    read_prior_budget: float = 0.35
    # identity floor for a read to contribute to the known-species prior.
    # Deliberately low: congeneric reads match at 90-97% and are precisely the
    # ones the k-mer layer confuses, so filtering at 97% would remove the signal.
    read_prior_min_pident: float = 60.0

    # ---- within-genus rebalancing ----
    # Genus totals from the EM are unbiased but the within-genus split is
    # capture-biased (the latent node always loses because it has few contigs).
    # Re-derive the split from read-level protein identity, which does not
    # depend on assembly. Measured effect: novel retention 20-40% -> 60-90%.
    within_genus_rebalance: bool = True
    # None selects this source only when the full translated-read stream is absent.
    use_contig_orphan_rebalance: bool | None = None
    # Identity cut that splits a read-level protein hit into "belongs to a known
    # congener" vs "belongs to an unsequenced congener". Calibrated on the
    # 30-genome benchmark by sweeping 85-97%: below the cut, 92-97% of reads are
    # truly hold-out origin; above it, 92-99% are truly known. 85% is the
    # best-performing operating point (known L1 17.85 pp, novel L1 7.70 pp).
    within_genus_identity_cut: float = 85.0
    # identity at or above which a read is attributed to a *strain* of a known
    # species rather than to an unsequenced congener. 97% corresponds to the
    # ANI species boundary; raising/lowering this is how the plan's "black hole"
    # risk (reef 2) is controlled. Reads in [within_genus_identity_cut,
    # strain_identity_cut) count as latent-species evidence, reads at or above
    # strain_identity_cut are folded into the co-specific reference.
    strain_identity_cut: float = 97.0

    # Identity below which a protein hit is too distant to be the DB species
    # itself and therefore signals a *different genus* within the same family.
    # Calibrated on the L3 benchmark: a removed Klebsiella genus shows median
    # identity 75.6% against Escherichia references, while genuine Escherichia
    # contigs sit at 100%. 90% separates them with a wide margin.
    family_identity_cut: float = 90.0

    # ---- v0.4: AAI evolutionary-tier routing ----
    # Standard microbial-genomics boundaries (AAI, average amino-acid identity).
    # Measured support: removed Klebsiella contigs sit at 75.6% AAI against
    # Escherichia, genuine Escherichia at 100%, intra-genus novel species at
    # 85-95%. These cuts are therefore both principled and data-supported.
    aai_strain_cut: float = 96.5        # >= this => same species (strain)
    aai_genus_cut: float = 82.0         # [82, 96.5) => novel species in genus
    aai_family_cut: float = 65.0        # [65, 82)  => novel genus in family

    # Run the AAI ladder only when the dataset actually contains a whole-genus
    # hold-out (a genus with no known members).
    #
    # DEFAULT OFF. Isolated ablation on L3 (isolate_v06.py) shows the ladder
    # *hurts*: v0.3's genus/family router detects 8/8 novel nodes with 9.8%
    # Klebsiella retention, while enabling the ladder drops this to 5/8 and
    # 8.5%. The reason is that Klebsiella's proteins hit Escherichia at high
    # identity, so the AAI ladder's tier-2 (82-96.5%) fires and routes them to
    # Escherichia's latent node instead of Enterobacteriaceae. The ladder is
    # kept for datasets where the surviving congeners are genuinely distant.
    aai_gate_on_absent_genus: bool = False

    # Guard for the species tier: a contig may only be absorbed into a known
    # species on AAI alone when it *also* carries some DNA signal. Without this
    # a distant contig with a few hyper-conserved genes would be absorbed.
    aai_strain_species_frac_floor: float = 0.20

    # Domain-level hit filtering (removes cross-family false support).
    aai_min_qcov: float = 0.55
    aai_min_bitscore: float = 80.0
    # Co-linearity requirement for a family call.
    aai_min_cogene_support: int = 2
    # Exempt single-ORF contigs from the co-linearity vote when the lone hit is
    # strong. Short metagenomic contigs often carry exactly one gene; on L3, 21
    # gene-bearing contigs were dropped solely by the gene-count gate.
    aai_allow_single_gene: bool = True
    aai_single_gene_min_bitscore: float = 60.0
    aai_single_gene_min_qcov: float = 0.50

    # Fallback for short contigs with no usable ORF: trust family-level k-mers.
    aai_fallback_species_frac: float = 0.05
    aai_fallback_family_kmer_frac: float = 0.15
    # A contig whose protein names a known congener but whose DNA has essentially
    # no species-level k-mers for it is a cross-layer contradiction. Tested on
    # L3: routing these to the latent node improved Klebsiella recall only when
    # the genus was absent AND the target was the family node; routing them to a
    # *present* genus' latent node stole mass from that genus (Shewanella
    # retention jumped to 125%, Klebsiella fell to 8.5%). Disabled by default;
    # the exclusive-likelihood fix carries the gain instead.
    aai_dna_contradiction_frac: float = 0.15
    aai_use_contradiction_route: bool = False

    # ---- v0.4: genus-level mixture deconvolution ----
    # "ratio_b" (closed-form on the 82-97% band) validated best offline:
    # mean novel-fraction error 0.012 vs 0.045 for a 3-band MLE and 0.068 for
    # the v0.3 hard threshold.
    deconvolution_method: str = "ratio_b"
    # Dirichlet-style prior toward the contig-ignited expectation. Keeps genera
    # with very few protein hits from producing unstable fractions.
    deconvolution_prior_strength: float = 500.0
    # ---- v0.6: exclusive latent likelihood ----
    # When a contig is routed to a latent node, the likelihood row must place
    # (almost) all mass on that node. Otherwise an absent genus' contigs -- whose
    # protein hits are labelled with a surviving congener -- are absorbed by that
    # congener during EM, and the latent node never accumulates mass even though
    # the router assigned thousands of reads to it.
    #
    # Measured on L3: before the fix every genus-routed Klebsiella contig had
    # L[570] = 0.0000 and Klebsiella retention was 4.8%. After: 10.0% and 8/8
    # novel detection. This is the single most effective v0.6 change.
    exclusive_latent_likelihood: bool = True

    # Enable the deconvolution-based within-genus split.
    #
    # DEFAULT OFF. Offline validation showed the solver recovers the novel share
    # of *protein-hit* reads very accurately (mean |err| 0.011 across five
    # genera), but applying that share as a post-hoc multiplier on the EM's genus
    # total double-counts the hit-rate difference between novel and known
    # genomes (r = h_novel/h_known = 0.70) and made Escherichia over-capture
    # (141% retention, known L1 13.77 -> 16.08 pp).
    #
    # v0.5 injects the solved novel mass as an EM *observation* instead, so the
    # E/M iterations weigh it against contig and orphan evidence rather than
    # letting a post-hoc step overwrite the result. Enable with
    # ``deconvolution_em_weight`` controlling how strongly it is trusted.
    use_deconvolution: bool = False
    # Trust multiplier for the injected deconvolution observation. 1.0 means the
    # solved novel read count is treated with the same confidence as one raw
    # read; >1 sharpens, <1 softens.
    deconvolution_em_weight: float = 1.0
    # multiplier applied to the latent node's read-level evidence. Calibrated on
    # the 30-genome benchmark by sweeping 0.0-1.0: 0.4 is the optimum
    # (known L1 13.77 pp, novel L1 1.96 pp, 5/5 detected, retention 68-106%).
    # Values >0.5 over-capture (retention >110%) and push known-species error up.
    within_genus_latent_prior: float = 0.4

    # ---- module 4 ----
    # synteny window (number of neighbouring genes) for HGT consistency
    synteny_window: int = 2
    # a gene is flagged as putative HGT if its host posterior is below this
    hgt_posterior_threshold: float = 0.35

    # ---- runtime ----
    threads: int = 8
    verbose: bool = True
    qname_mode: str = "mate_normalized"
    enable_concordant_species_rescue: bool = True
    concordant_rescue_min_species_frac: float = 0.10
    concordant_rescue_min_clade_frac: float = 0.50
    concordant_rescue_min_scored_genes: int = 1

    def __post_init__(self):
        from .read_ids import QNAME_MODES
        if self.qname_mode not in QNAME_MODES:
            raise ValueError(f"Unknown qname_mode: {self.qname_mode!r}")

    def to_dict(self) -> dict:
        return asdict(self)
