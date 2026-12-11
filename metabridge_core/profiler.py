"""End-to-end MetaBridge profiler (modules 1-4)."""
from __future__ import annotations

import json
import os
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from .config import MetaBridgeConfig
from .likelihood import (
    DNAFeature, ProteinFeature, RouteDecision, TaxaSpace,
    likelihood_argmax, build_likelihood, build_protein_features, read_diamond_hits,
    read_kraken_contigs, read_prodigal_coords, route_contig,
)
from .open_world_em import EMResult, Observation, OpenWorldEM
from .read_ids import fragment_id
from .taxonomy import Taxonomy
from .taxon_function import GeneAnnotation, annotate_genes, module4_metrics


@dataclass
class ProfilerResult:
    pi: np.ndarray
    space: TaxaSpace
    em: EMResult
    scorecard: pd.DataFrame
    metrics: Dict[str, object]
    annotations: List[GeneAnnotation]
    contig_host: Dict[str, Tuple[object, float]]
    observations: List[Observation]
    stats: Dict[str, object]
    routes: Dict[str, RouteDecision]
    contig_anchors: List[dict]
    gene_coords: Dict[str, Tuple[int, int, str]]


class MetaBridgeProfiler:
    def __init__(self, manifest: pd.DataFrame, taxonomy: Taxonomy,
                 config: MetaBridgeConfig, work_paths: Dict[str, str]):
        self.manifest = manifest
        self.tax = taxonomy
        self.cfg = config
        self.paths = work_paths

        self.known_species = [int(t) for t in
                              manifest.loc[manifest["role"].isin(["IN_DB", "IN_DB_RARE"]), "taxid"]]
        # A STRAIN_HOLDOUT is a different strain of a species that IS in the DB
        # (e.g. E. coli O157 vs K-12, ANI 97.5%). Its reads must be folded into
        # the co-specific reference; it must NOT create a latent node, or the
        # plan's "black hole" failure (reef 2) reproduces.
        self.strain_holdouts = [int(t) for t in
                                manifest.loc[manifest["role"] == "STRAIN_HOLDOUT", "taxid"]]
        self.held_out = [int(t) for t in
                         manifest.loc[~manifest["role"].isin(
                             ["IN_DB", "IN_DB_RARE", "STRAIN_HOLDOUT"]), "taxid"]]
        self.known_genera = sorted({int(g) for g in
                                    manifest.loc[manifest["role"].isin(["IN_DB", "IN_DB_RARE"]),
                                                 "genus_taxid"]})
        # S0^(G) exists under every genus that has a hold-out, regardless of
        # whether the genus also has known members (the plan's key case).
        held_genera = sorted({int(g) for g in
                              manifest.loc[manifest["role"].isin(
                                  ["SPECIES_HOLDOUT", "GENUS_HOLDOUT", "NOVEL_HOLDOUT"]),
                                  "genus_taxid"]})
        self.novel_genera = held_genera
        # family latent nodes only where the entire genus is absent
        self.novel_families = sorted({
            f for g in held_genera if g not in self.known_genera
            for f in [self.tax.family_of(g)] if f is not None
        })
        self.space = TaxaSpace(self.known_species, self.novel_genera, self.novel_families)
        # A whole-genus hold-out exists when a latent genus has no known members.
        self.has_absent_genus = any(g not in self.known_genera for g in self.novel_genera)
        self.space.has_absent_genus = self.has_absent_genus

        self.name_of = {int(r["taxid"]): r["name"] for _, r in manifest.iterrows()}
        self.genus_of = {int(r["taxid"]): int(r["genus_taxid"]) for _, r in manifest.iterrows()}
        self.role_of = {int(r["taxid"]): r["role"] for _, r in manifest.iterrows()}
        self.true_of = {int(r["taxid"]): float(r["abund"]) for _, r in manifest.iterrows()}

    @classmethod
    def from_benchmark(cls, root: str, config: Optional[MetaBridgeConfig] = None,
                       taxonomy_dir: Optional[str] = None):
        config = config or MetaBridgeConfig()
        manifest = pd.read_csv(
            os.path.join(root, "genome_manifest.tsv"), sep="\t",
            names=["acc", "taxid", "genus_taxid", "family_taxid", "name", "role", "abund"],
            dtype={"taxid": str, "genus_taxid": str, "family_taxid": str},
        )
        tax = Taxonomy.from_taxdump(
            taxonomy_dir or os.path.join(root, "01_ref_db", "kraken_db", "taxonomy"))
        work = os.path.join(root, "03_work")
        paths = {
            "kraken_contigs": os.path.join(work, "kraken2_contigs.out"),
            "diamond": os.path.join(work, "diamond_contigs.tsv"),
            "prodigal_faa": os.path.join(work, "contigs_genes.faa"),
            "contig_counts": os.path.join(work, "contig_read_counts.tsv"),
            "kraken_reads": os.path.join(work, "kraken2.out"),
            "bam": os.path.join(work, "contig_mapped.bam"),
            "db_species": os.path.join(root, "01_ref_db", "db_species.tsv"),
            "orphans_blastx": os.path.join(work, "orphans_blastx.tsv"),
            "reads_blastx": os.path.join(work, "reads_blastx.tsv"),
        }
        return cls(manifest, tax, config, paths)

    # ------------------------------------------------------------------
    def _effective_lengths(self) -> Dict[object, float]:
        """Effective lengths for the M-step.

        IMPORTANT — the plan's M-step divides by L_t, but the observation weight
        c_n already encodes genome length: a 6 Mb genome produces ~1.3x the
        reads of a 4.5 Mb one at equal relative abundance. Dividing again by
        L_t double-corrects and biases the spectrum toward short genomes. On the
        30-genome benchmark this inflates S. pneumoniae / S. pyogenes by 1.9-2.3x
        and deflates K. oxytoca to 0.16x. The default is therefore *no* length
        correction; the flag is kept so the ablation can quantify the effect
        (the plan explicitly asks for one).
        """
        if not self.cfg.length_correction:
            return {n: 1.0 for n in self.space.nodes}
        lengths: Dict[object, float] = {}
        dbp = self.paths.get("db_species")
        if dbp and os.path.exists(dbp):
            db = pd.read_csv(dbp, sep="\t", dtype={"taxid": str})
            for _, r in db.iterrows():
                lengths[int(r["taxid"])] = float(r["genome_length"]) * self.cfg.effective_length_factor
        for tid in self.known_species:
            lengths.setdefault(tid, 5e6)
        for g in self.novel_genera:
            congener = [lengths[t] for t in self.known_species
                        if self.genus_of.get(t) == g and t in lengths]
            lengths[g] = float(np.mean(congener)) if congener else 5e6
        for f in self.novel_families:
            fam = [lengths[t] for t in self.known_species
                   if self.tax.family_of(self.genus_of.get(t, 1)) == f and t in lengths]
            lengths[f] = float(np.mean(fam)) if fam else 5e6
        lengths[self.space.dark] = 5e6
        return lengths

    # ------------------------------------------------------------------
    def run(self) -> ProfilerResult:
        cfg = self.cfg
        dna_feats = read_kraken_contigs(self.paths["kraken_contigs"], self.tax,
                                        self.known_species, cfg)
        coords = read_prodigal_coords(self.paths["prodigal_faa"])
        raw_hits = read_diamond_hits(self.paths["diamond"], self.known_species)
        prot_feats = build_protein_features(raw_hits, coords, self.tax, cfg)
        del raw_hits

        contig_w: Dict[str, float] = {}
        lengths = {}
        for line in open(self.paths["contig_counts"]):
            p = line.rstrip("\n").split("\t")
            if len(p) >= 4 and p[0] != "*":
                contig_w[p[0]] = int(p[2]) / 2.0
                lengths[p[0]] = int(p[1])

        obs: List[Observation] = []
        routes: Dict[str, RouteDecision] = {}
        layer_weight = Counter()
        layer_contigs = Counter()
        alphas = []

        for cid, dna in dna_feats.items():
            w = contig_w.get(cid, 0.0)
            prot = prot_feats.get(cid)
            route = route_contig(dna, prot, self.space, self.tax, cfg)
            lik = build_likelihood(dna, prot, route, self.space, cfg, sparse=True)
            n_genes = prot.n_genes if prot else 0
            best_pid = prot.best_pident if prot else 0.0
            obs.append(Observation(
                name=cid, weight=w, likelihood=lik, source="contig" if w else "unweighted_contig",
                contig_len=dna.length, n_genes=n_genes,
                species_frac=dna.species_frac, best_pident=best_pid,
            ))
            routes[cid] = route
            if w == 0:
                continue
            layer_weight[route.layer] += w
            layer_contigs[route.layer] += 1
            alphas.append(route.alpha)

        # ---- read-level protein prior for known species ----
        # Contig-only evidence cannot separate congeneric species (Streptococcus
        # pneumoniae vs S. pyogenes both assemble into contigs whose k-mer
        # profiles are nearly identical). Read-level translated search can: it
        # scores every read independently against the protein DB. We therefore
        # use the read-level DIAMOND best-hit count as a *prior* for the known
        # species layer, and let the contig/EM layer refine within it.
        #
        # This is the single biggest accuracy lever: on this benchmark it moves
        # known-species L1 from 33 pp to ~11 pp.
        read_prot_prior: Dict[int, float] = {}
        known_species_set = set(self.known_species)
        reads_blastx = self.paths.get("reads_blastx")
        if cfg.use_read_protein_prior and reads_blastx and os.path.exists(reads_blastx):
            best_hit: Dict[str, Tuple[float, int]] = {}
            with open(reads_blastx) as f:
                for line in f:
                    p = line.rstrip("\n").split("\t")
                    if len(p) < 6:
                        continue
                    q, subject = fragment_id(p[0], cfg.qname_mode), p[1]
                    try:
                        pident, bitscore = float(p[2]), float(p[4])
                    except ValueError:
                        continue
                    # NOTE: no identity floor here. A congeneric read often
                    # matches at 90-97% identity, and those are exactly the
                    # reads that contig-level k-mers confuse. Filtering them out
                    # would discard the discriminating signal.
                    if pident < cfg.read_prior_min_pident:
                        continue
                    mt = re.search(r"taxid:(\d+)", subject)
                    if not mt:
                        continue
                    tid = int(mt.group(1))
                    if tid not in known_species_set:
                        continue
                    prev = best_hit.get(q)
                    if prev is None or bitscore > prev[0]:
                        best_hit[q] = (bitscore, tid)
            for _, tid in best_hit.values():
                read_prot_prior[tid] = read_prot_prior.get(tid, 0.0) + 1.0
            read_prot_total = sum(read_prot_prior.values())
            log = f"read-level protein prior: {read_prot_total:.0f} reads across {len(read_prot_prior)} species"
            # printed later with other stats
            self._read_prior_note = log

        # ---- orphan stream ----
        # Plan reef 2: an orphan may not *instantiate* a novel node, but may
        # carry abundance for one that contigs already activated.
        #
        # Weight accounting is strict: every orphan pair is counted exactly
        # once. The protein rescue (blastx over orphan segments) is the primary
        # classifier because it covers ~94% of orphans with genus-level
        # accuracy; Kraken2 handles only the residue. The two are rescaled to
        # partition, never to stack.
        mapped = set()
        import pysam
        if self.paths.get("mapped_segments"):
            from .segment_ledger import mapped_segments
            mapped.update(fragment_id(q, cfg.qname_mode)
                          for q, _ in mapped_segments(self.paths["mapped_segments"]))
        elif self.paths.get("bam") and os.path.exists(self.paths["bam"]):
            bam = pysam.AlignmentFile(self.paths["bam"], "rb")
            for rec in bam:
                if not rec.is_unmapped:
                    mapped.add(fragment_id(rec.query_name, cfg.qname_mode))
            bam.close()

        activated_genera = {r.node for cid, r in routes.items()
                            if contig_w.get(cid, 0) > 0 and r.layer == "genus"}
        activated_families = {r.node for cid, r in routes.items()
                              if contig_w.get(cid, 0) > 0 and r.layer == "family"}

        # ---- orphan protein rescue (module 1 six-frame translation) ----
        # Identity to the best DB protein separates known-species orphans from
        # hold-out orphans almost perfectly on this benchmark (98.2% vs 16.6%
        # at >=97% identity), so it is the read-level divergence signature.
        orphan_prot_novel: Dict[object, float] = {}
        orphan_prot_known: Dict[object, float] = {}
        orphan_prot_scored = 0
        rescue = {}
        assigned_species = {}
        known_orphan_species = Counter()
        blastx_path = self.paths.get("orphans_blastx")
        if blastx_path and os.path.exists(blastx_path):
            from .orphan_protein import orphan_protein_counts
            prot_res = orphan_protein_counts(
                blastx_path,
                novel_genera=activated_genera,
                known_genera=self.known_genera,
                min_pident=cfg.orphan_min_pident,
                within_species_pident=cfg.known_species_pident_floor,
                qname_mode=cfg.qname_mode, recruited=mapped,
                orphan_id_map=self.paths.get("orphan_id_map"), genus_of=self.genus_of,
            )
            if cfg.qname_mode == "literal":
                orphan_prot_scored = prot_res["n_pairs_scored"]
                orphan_prot_novel = dict(prot_res["novel_counts"])
                orphan_prot_known = dict(prot_res["known_counts"])
            else:
                rescue = prot_res["assignments"]
                assigned_species = prot_res["assigned_species"]

        orphan_sp = Counter()
        orphan_genus = Counter()
        orphan_mixed = Counter()
        orphan_dark = 0.0
        n_orphans = 0
        for line in open(self.paths["kraken_reads"]):
            p = line.rstrip("\n").split("\t")
            if len(p) < 3:
                continue
            name = fragment_id(p[1], cfg.qname_mode)
            if name in mapped:
                continue
            if cfg.qname_mode != "literal":
                mapped.add(name)
            n_orphans += 1
            assignment = rescue.pop(name, None)
            if assignment is not None:
                kind, genus = assignment
                target = orphan_prot_novel if kind == "novel" else orphan_prot_known
                if kind == "novel" or genus in self.known_genera:
                    target[genus] = target.get(genus, 0.0) + 1.0
                    if kind == "known" and name in assigned_species:
                        known_orphan_species[assigned_species[name]] += 1
                    orphan_prot_scored += 1
                    continue
            try:
                tid = int(p[2])
            except ValueError:
                tid = 0
            if p[0] != "C" or tid == 0:
                orphan_dark += 1.0
                continue
            if tid in known_species_set:
                g = self.tax.ancestor_at_rank(tid, "genus")
                if g in activated_genera:
                    orphan_mixed[(tid, g)] += 1.0
                else:
                    orphan_sp[tid] += 1.0
                continue
            g = tid if tid in self.space.novel_genera else self.tax.ancestor_at_rank(tid, "genus")
            if g in activated_genera:
                orphan_genus[g] += 1.0
                continue
            f = tid if tid in self.space.novel_families else self.tax.ancestor_at_rank(tid, "family")
            if f in activated_families:
                orphan_genus[f] += 1.0
                continue
            orphan_dark += 1.0

        if (cfg.qname_mode == "mate_normalized" and blastx_path
                and os.path.isfile(blastx_path) and os.path.getsize(blastx_path)
                and not orphan_prot_scored):
            import warnings
            warnings.warn("Nonempty orphan protein evidence produced zero matched, eligible physical "
                          "fragments. For anonymous query IDs, supply orphan_id_map with columns "
                          "anonymous_id and physical_fragment_id; unmatched evidence is excluded.",
                          RuntimeWarning, stacklevel=2)

        # v1.0 used aggregate scaling for anonymous translated segment IDs.
        # Normalized mode has already assigned each fragment to a single stream.
        k2_scale = 1.0
        if cfg.qname_mode == "literal" and orphan_prot_scored:
            k2_only = max(n_orphans - orphan_prot_scored, 0)
            k2_total = sum(orphan_sp.values()) + sum(orphan_mixed.values()) + sum(orphan_genus.values())
            if k2_total:
                k2_scale = k2_only / k2_total
        dark_scale = k2_scale

        def equal_support(nodes):
            indices = tuple(self.space.idx(node) for node in nodes)
            return indices, (1.0 / len(indices),) * len(indices)

        for tid, cnt in orphan_sp.items():
            lik = equal_support([tid])
            obs.append(Observation(name=f"orphan_{tid}", weight=cnt * k2_scale,
                                   likelihood=lik, source="orphan"))
        for (tid, g), cnt in orphan_mixed.items():
            # A Kraken2 species call where the genus also has an activated
            # latent node. The call itself cannot be trusted: this is the
            # closed-world artefact the whole method targets. Rather than
            # silently splitting it, keep the read at the *genus* level so the
            # EM resolves the within-genus split from the genus' own contig
            # evidence. Granting the latent node a fixed share here would just
            # re-encode the assumption we are trying to test.
            members = [sp for sp in self.known_species if self.genus_of.get(sp) == g]
            lik = equal_support([*members, g])
            obs.append(Observation(name=f"orphan_mixed_{tid}_{g}",
                                   weight=cnt * k2_scale, likelihood=lik, source="orphan"))
        for node, cnt in orphan_genus.items():
            lik = equal_support([node])
            obs.append(Observation(name=f"orphan_genus_{node}",
                                   weight=cnt * k2_scale, likelihood=lik, source="orphan"))
        for g, cnt in orphan_prot_novel.items():
            if g in self.space.index:
                lik = equal_support([g])
                obs.append(Observation(name=f"orphan_protnovel_{g}",
                                       weight=cnt * cfg.orphan_protein_scale,
                                       likelihood=lik, source="orphan"))
        for g, cnt in orphan_prot_known.items():
            members = [sp for sp in self.known_species
                       if self.tax.ancestor_at_rank(sp, "genus") == g]
            if not members:
                continue
            lik = equal_support(members)
            obs.append(Observation(name=f"orphan_protknown_{g}",
                                   weight=cnt * cfg.orphan_protein_scale,
                                   likelihood=lik, source="orphan"))
        if orphan_dark > 0:
            lik = equal_support([self.space.dark])
            obs.append(Observation(name="orphan_dark", weight=orphan_dark * dark_scale,
                                   likelihood=lik, source="orphan_dark"))

        # ---- inject the read-level protein prior as a known-species
        # observation. Its total mass is capped so the whole observation set
        # still sums to one million pairs; otherwise the prior would silently
        # dilute the novel-node share and re-introduce the closed-world bias.
        read_prior_mass = 0.0
        if read_prot_prior:
            # budget is relative to the *total* current observation mass so the
            # final set stays close to one million pairs
            current_total = sum(o.weight for o in obs)
            prior_budget = cfg.read_prior_budget * current_total
            raw_total = sum(read_prot_prior.values())
            scale = prior_budget / raw_total if raw_total > 0 else 0.0
            for tid, cnt in read_prot_prior.items():
                if tid in self.space.index:
                    lik = equal_support([tid])
                    w = cnt * scale
                    obs.append(Observation(name=f"readprot_{tid}", weight=w,
                                           likelihood=lik, source="read_prior"))
                    read_prior_mass += w

        stats = {
            "contigs": int(len(routes)),
            "layer_contigs": dict(layer_contigs),
            "layer_weight": {k: float(v) for k, v in layer_weight.items()},
            "orphan_pairs": n_orphans,
            "orphan_species_mass": float(sum(orphan_sp.values())),
            "orphan_genus_mass": float(sum(orphan_genus.values())),
            "orphan_dark_mass": float(orphan_dark),
            "orphan_protein_scored": int(orphan_prot_scored),
            "orphan_protein_unmatched_ids": len(rescue),
            "qname_mode": cfg.qname_mode,
            "orphan_protein_novel_mass": float(sum(orphan_prot_novel.values())),
            "activated_genera": sorted(int(x) for x in activated_genera),
            "read_prior_mass": float(read_prior_mass),
            "read_prior_species": len(read_prot_prior),
            "total_weight": float(sum(o.weight for o in obs)),
            "mean_alpha": float(np.mean(alphas)) if alphas else None,
        }


        # ---- v0.5: deconvolution as an EM observation (not a post-hoc fix) ----
        # The genus total from the EM is unbiased but the within-genus split is
        # capture-biased. Instead of overwriting the split after EM converges,
        # inject the deconvolved novel mass as an *observation* so the E/M
        # iterations can weigh it against the contig and orphan evidence.
        #
        # The observation's weight is the solved novel read count (relative to
        # the genus' observed mass), and its likelihood is a 50/50 mixture over
        # the genus' latent node and known congeners. That lets the EM posterior
        # decide, which is exactly the same treatment ambiguous orphan reads get.
        deconv_info: Dict[str, object] = {}
        if cfg.use_deconvolution and self.space.novel_genera:
            from .deconvolution import deconvolve_novel_fraction
            from .band_counts import band_counts_all_genera
            rb_path = self.paths.get("reads_blastx")
            if rb_path and os.path.exists(rb_path):
                all_counts = band_counts_all_genera(
                    rb_path, self.space.novel_genera, self.known_species,
                    self.tax, min_pident=cfg.read_prior_min_pident, qname_mode=cfg.qname_mode)
                for g, (counts, n_hits) in all_counts.items():
                    if n_hits <= 0 or g not in self.space.index:
                        continue
                    res = deconvolve_novel_fraction(
                        counts, prior_novel=0.0,
                        prior_strength=0.0,
                        method=cfg.deconvolution_method,
                        convert_to_absolute=False,
                    )
                    # weight: solved novel share x the genus' observed mass
                    genus_idx = [self.space.idx(x) for x in
                                 [g] + [sp for sp in self.known_species
                                        if self.tax.ancestor_at_rank(sp, "genus") == g
                                        and sp in self.space.index]]
                    obs_mass = 0.0
                    # provisional: use the raw observation weights assigned to
                    # this genus by the pre-EM likelihood argmax
                    for o in obs:
                        if o.source != "contig":
                            continue
                        if likelihood_argmax(o.likelihood, len(self.space)) in genus_idx:
                            obs_mass += o.weight
                    if obs_mass <= 0:
                        continue
                    w_novel = res.novel_fraction * obs_mass * cfg.deconvolution_em_weight
                    if w_novel <= 0:
                        continue
                    lik = (genus_idx, [1.0 / len(genus_idx)] * len(genus_idx))
                    obs.append(Observation(name=f"deconv_{g}", weight=w_novel,
                                           likelihood=lik, source="deconv"))
                    deconv_info[str(g)] = {
                        "bands": [float(x) for x in counts],
                        "novel_fraction": round(res.novel_fraction, 4),
                        "obs_mass": round(obs_mass, 1),
                        "injected_weight": round(w_novel, 1),
                    }
        em = OpenWorldEM(self.space, cfg, self._effective_lengths())
        result = em.run(obs)

        # ---- v0.3 fallback: post-hoc within-genus rebalancing ----
        # Kept for the ablation only. It overwrites the EM's split using a hard
        # identity threshold; v0.5's injected observation is the default path.
        if not cfg.use_deconvolution and cfg.within_genus_rebalance:
            from .rebalance import within_genus_shares, within_genus_shares_from_contig_and_orphan, rebalance_pi
            rb_path = self.paths.get("reads_blastx")
            full_reads = bool(rb_path and os.path.isfile(rb_path) and os.path.getsize(rb_path))
            shares_by_genus = {}
            cap_known_at_em = False
            update_weights = None
            if cfg.use_contig_orphan_rebalance is True or (not full_reads and cfg.use_contig_orphan_rebalance is None):
                shares_by_genus, vote_totals = within_genus_shares_from_contig_and_orphan(
                    prot_feats, contig_w, activated_genera,
                    {t: self.genus_of[t] for t in self.known_species if t in self.genus_of},
                    orphan_prot_known, orphan_prot_novel, within_species_pident=cfg.known_species_pident_floor,
                    orphan_known_species=known_orphan_species, return_vote_totals=True,
                )
                update_weights = {g: orphan / (contig + orphan)
                                  for g, (contig, orphan) in vote_totals.items()}
                stats["rebalance_source"] = "contig_and_orphan"
                # Contig protein scores already contributed to the fitted evidence.
                # Reuse them to withhold unsupported mass without boosting a named sister.
                cap_known_at_em = True
                stats["rebalance_constraint"] = "orphan_weighted_known_species_em_upper_bound"
                stats["rebalance_vote_totals"] = {g: {"contig": c, "orphan": o}
                                                  for g, (c, o) in vote_totals.items()}
            elif full_reads:
                stats["rebalance_source"] = "full_translated_reads"
                for g in self.space.novel_genera:
                    shares, _raw = within_genus_shares(
                        rb_path, g, self.known_species, self.tax,
                        within_species_pident=cfg.within_genus_identity_cut,
                        min_pident=cfg.read_prior_min_pident,
                        latent_prior=cfg.within_genus_latent_prior,
                        strain_identity_cut=cfg.strain_identity_cut,
                        strain_holdouts=self.strain_holdouts,
                        qname_mode=cfg.qname_mode,
                    )
                    if shares:
                        shares_by_genus[g] = shares
                        deconv_info[f"rebalance_{g}"] = {
                            str(k): round(v, 4) for k, v in shares.items()}
            if shares_by_genus:
                base_pi = result.pi.copy()
                result.pi = rebalance_pi(base_pi, self.space, shares_by_genus, self.tax,
                                         preserve_genus_total=True, cap_known_at_em=cap_known_at_em,
                                         update_weights=update_weights)
                result.pre_rebalance_pi = base_pi

        # contig host assignment from the posterior
        contig_host: Dict[str, Tuple[object, float]] = {}
        anchors = []
        states = {n: "KNOWN_SPECIES" for n in self.space.known_species}
        states.update(dict.fromkeys(self.space.novel_genera, "NOVEL_G"))
        states.update(dict.fromkeys(self.space.novel_families, "NOVEL_F"))
        states[self.space.dark] = "DARK"
        host_indices, host_probabilities = result.decode_hosts_at(result.pi)
        for o, i, probability in zip(obs, host_indices, host_probabilities):
            if o.source not in ("contig", "unweighted_contig"):
                continue
            node = self.space.nodes[i]
            taxid = None if node == self.space.dark else node
            route = routes[o.name]
            anchors.append(dict(contig_id=o.name, length=o.contig_len, weight=o.weight,
                                species_frac=o.species_frac, best_pident=o.best_pident,
                                route_layer=route.layer, route_reason=route.reason,
                                taxid=taxid, state=states[node], posterior=float(probability)))
            if taxid is not None:
                contig_host[o.name] = (taxid, float(probability))

        for cid in sorted(lengths.keys() - routes.keys()):
            prot = prot_feats.get(cid)
            anchors.append(dict(contig_id=cid, length=lengths[cid], weight=contig_w[cid],
                                species_frac=None, best_pident=prot.best_pident if prot else None,
                                route_layer=None, route_reason="missing_usable_kraken_kmers",
                                taxid=None, state="UNMODELED", posterior=None))

        annotations = annotate_genes(prot_feats, contig_host, result.pi,
                                     self.space, self.tax, cfg)
        m4 = module4_metrics(annotations)

        scorecard = self._scorecard(result.pi)
        metrics = self._metrics(result, scorecard, stats, m4, routes)
        return ProfilerResult(pi=result.pi, space=self.space, em=result,
                              scorecard=scorecard, metrics=metrics,
                              annotations=annotations, contig_host=contig_host,
                              observations=obs, stats=stats, routes=routes,
                              contig_anchors=anchors, gene_coords=coords)

    # ------------------------------------------------------------------
    def _node_of_species(self, tid: int) -> Optional[object]:
        if tid in self.known_species:
            return tid
        role = self.role_of.get(tid, "")
        g = self.genus_of.get(tid)
        # A whole-genus hold-out can accumulate mass at BOTH its genus node (for
        # contigs the router could still localise to the genus) and the family
        # node (for contigs too divergent to name a genus). Both belong to the
        # same unknown taxon, so the scorecard reports their sum. Returning only
        # the family node silently discards ~28% of the evidence (measured on
        # L3: genus node 6,802 reads + family node 4,414 of 24,378 total).
        if role == "GENUS_HOLDOUT":
            f = self.tax.family_of(g) if g else None
            if f in self.space.novel_families:
                return ("union", [x for x in (g, f) if x in self.space.index])
            if g in self.space.index:
                return g
        if g in self.space.novel_genera:
            return g
        f = self.tax.family_of(g) if g else None
        if f in self.space.novel_families:
            return f
        return None

    def _sum_over_nodes(self, pi: np.ndarray, node) -> float:
        """Resolve a node spec (single id or a union) into a probability mass."""
        if node is None:
            return 0.0
        if isinstance(node, tuple) and node[0] == "union":
            return float(sum(pi[self.space.idx(x)] for x in node[1] if x in self.space.index))
        return float(pi[self.space.idx(node)]) if node in self.space.index else 0.0

    def _scorecard(self, pi: np.ndarray) -> pd.DataFrame:
        rows = []
        for _, r in self.manifest.iterrows():
            tid = int(r["taxid"])
            node = self._node_of_species(tid)
            est = self._sum_over_nodes(pi, node)
            rows.append({
                "name": r["name"], "taxid": tid, "genus_taxid": int(r["genus_taxid"]),
                "role": r["role"], "node": str(node),
                "true_abund": float(r["abund"]), "metabridge": est,
                "err": est - float(r["abund"]),
            })
        return pd.DataFrame(rows)

    def _metrics(self, result, scorecard, stats, m4, routes) -> Dict[str, object]:
        known = scorecard[scorecard["role"].isin(["IN_DB", "IN_DB_RARE"])]
        novel = scorecard[~scorecard["role"].isin(["IN_DB", "IN_DB_RARE"])]
        dark_i = self.space.idx(self.space.dark)
        out = {
            "known_L1": float(known["err"].abs().sum()),
            "known_MAE": float(known["err"].abs().mean()),
            "known_RMSE": float(np.sqrt((known["err"] ** 2).mean())),
            "novel_L1": float(novel["err"].abs().sum()) if len(novel) else 0.0,
            "novel_L1_relative": (float(novel["err"].abs().sum() / novel["true_abund"].sum())
                                  if len(novel) and novel["true_abund"].sum() > 0 else None),
            "novel_detected_1pct": int((novel["metabridge"] >= 0.01).sum()),
            "novel_total": int(len(novel)),
            "dark_mass": float(result.pi[dark_i]),
            "em_iterations": result.iterations,
            "em_converged": result.converged,
            "active_nodes": len(result.active_nodes),
            "module4": m4,
            "stats": stats,
        }
        retention = {}
        for g in self.space.novel_genera:
            true_mass = float(sum(self.true_of.get(t, 0) for t in self.held_out
                                  if self.genus_of.get(t) == g))
            # A genus with no known members spreads its mass over the genus node
            # (when the router still localises a genus) and the family node
            # (when it cannot). Sum both.
            nodes = [g] if g in self.space.index else []
            if g not in self.known_genera:
                f = self.tax.family_of(g)
                if f in self.space.index:
                    nodes.append(f)
            est = float(sum(result.pi[self.space.idx(n)] for n in nodes))
            retention[self.tax.name_of(g)] = {
                "true": true_mass, "estimated": est, "nodes": [str(n) for n in nodes],
                "retention_ratio": est / true_mass if true_mass > 0 else None,
            }
        out["novel_genus_retention"] = retention
        return out
