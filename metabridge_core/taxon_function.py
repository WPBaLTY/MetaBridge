"""Module 4: bidirectional taxon-function recalibration and HGT decoupling.

After the open-world EM converges, every conserved gene is re-scored with the
sample-wide abundance spectrum as an empirical-Bayes prior:

    P(host(p)=t | p, pi) = pi_t * L_prot(t | p) / sum_t' pi_t' * L_prot(t' | p)

Genes whose own protein evidence disagrees with the host posterior of the contig
they sit on are flagged as putative HGT / mobile-element genes and receive a
dual label:
    host_taxon      : the contig's joint host assignment
    gene_origin     : the gene's own best taxonomic support
    hgt_flag        : whether the two conflict
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .config import MetaBridgeConfig
from .likelihood import ProteinFeature, TaxaSpace
from .taxonomy import Taxonomy


@dataclass
class GeneAnnotation:
    qseqid: str
    contig_id: str
    host_taxon: Optional[object]
    host_confidence: float
    gene_origin: Optional[object]
    gene_confidence: float
    hgt_flag: bool
    conserved: bool
    best_pident: float


def annotate_genes(
    protein_features: Dict[str, ProteinFeature],
    contig_host: Dict[str, Tuple[object, float]],
    pi: np.ndarray,
    space: TaxaSpace,
    taxonomy: Taxonomy,
    config: MetaBridgeConfig,
) -> List[GeneAnnotation]:
    """Empirical-Bayes gene annotation for every predicted gene."""
    out: List[GeneAnnotation] = []
    for cid, feat in protein_features.items():
        host, host_conf = contig_host.get(cid, (None, 0.0))
        for gh in feat.genes:
            # gene posterior over taxa using sample-wide pi as prior
            logits = np.full(len(space), -50.0)
            for node, s in gh.scores.items():
                if node in space.index:
                    idx = space.idx(node)
                    logits[idx] = config.protein_beta * s / gh.n_tied_species
            logits += np.log(np.maximum(pi, 1e-12))
            logits -= logits.max()
            post = np.exp(logits)
            s = post.sum()
            post = post / s if s > 0 else np.full(len(space), 1.0 / len(space))
            best_i = int(np.argmax(post))
            gene_origin = space.nodes[best_i]
            gene_conf = float(post[best_i])

            conserved = (gh.pident >= config.conserved_min_pident and gh.n_tied_species >= 2)
            hgt = False
            if host is not None and host in space.index:
                # conflict test: does the gene prefer an unrelated lineage?
                host_i = space.idx(host)
                if gene_origin != host:
                    # map species/genera to genus for a fair comparison
                    hg = _genus_node(host, taxonomy, space)
                    gg = _genus_node(gene_origin, taxonomy, space)
                    hgt = (hg != gg) and (gene_conf >= 0.5) and (post[host_i] < config.hgt_posterior_threshold)
                    # same-genus conflict is strain-level, not HGT
            out.append(GeneAnnotation(
                qseqid=gh.qseqid,
                contig_id=cid,
                host_taxon=host,
                host_confidence=host_conf,
                gene_origin=gene_origin,
                gene_confidence=gene_conf,
                hgt_flag=hgt,
                conserved=conserved,
                best_pident=gh.pident,
            ))
    return out


def _genus_node(node: object, taxonomy: Taxonomy, space: TaxaSpace) -> Optional[int]:
    if isinstance(node, int):
        if node in space.novel_genera or node in space.known_species:
            g = taxonomy.ancestor_at_rank(node, "genus")
            return g if g is not None else node
        return taxonomy.ancestor_at_rank(node, "genus")
    return None


def module4_metrics(
    annotations: Sequence[GeneAnnotation],
    truth_gene_host: Optional[Dict[str, str]] = None,
) -> Dict[str, float]:
    """Summary statistics for the taxon-function linkage layer."""
    n = len(annotations)
    if n == 0:
        return {"n_genes": 0}
    conserved = [a for a in annotations if a.conserved]
    hgt = [a for a in annotations if a.hgt_flag]
    metrics = {
        "n_genes": n,
        "n_conserved": len(conserved),
        "n_hgt_flagged": len(hgt),
        "hgt_fraction": len(hgt) / n,
        "mean_host_confidence": float(np.mean([a.host_confidence for a in annotations])),
        "mean_gene_confidence": float(np.mean([a.gene_confidence for a in annotations])),
    }
    if conserved:
        metrics["mean_conserved_host_conf"] = float(np.mean([a.host_confidence for a in conserved]))
    if truth_gene_host:
        correct = sum(1 for a in annotations
                      if a.host_taxon is not None
                      and str(a.host_taxon) == truth_gene_host.get(a.contig_id))
        metrics["host_linkage_accuracy"] = correct / n
    return metrics
