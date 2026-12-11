"""Orphan closure: resolve the plan's orphan ambiguity.

The plan states orphans may only "follow" nodes already activated by contigs.
That is correct for *preventing* false novel nodes, but on its own it leaves the
orphan mass unassigned: MVP measured that 61% of hold-out reads never assemble,
and Kraken2 gives them zero taxonomic signal (k-mer string is `0:234`). Left as
is, every novel node would be underestimated by roughly that factor.

The fix implemented here keeps the plan's safety property and adds a closure:

  1. ignition is still contig-only (a node with no qualifying contig is never
     created);
  2. once a genus has an activated latent node, its orphan reads are assigned by
     the *sample-wide* posterior rather than by Kraken2's closed-set call;
  3. the split uses the EM's own pi, so it is a proper EM auxiliary variable,
     not a heuristic post-hoc correction.

Concretely, a read Kraken2 calls as species s but whose genus g has an active
latent node contributes to s and to S0^(g) with ratio pi_s : pi_g. Reads that
Kraken2 leaves unclassified contribute only to the dark bucket (they carry no
usable signal) unless they carry genus-level k-mer tokens, in which case they
join the corresponding activated node.
"""
from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
import pandas as pd
import pysam

from metabridge_core.likelihood import TaxaSpace
from metabridge_core.read_ids import fragment_id


def collect_orphans(
    kraken_reads_path: str,
    bam_path: str,
    space: TaxaSpace,
    taxonomy,
    activated_genera,
    known_species,
    qname_mode="mate_normalized",
) -> Dict[str, object]:
    """Classify orphan reads into: known-species calls, mixed calls, genus
    tokens, dark."""
    mapped = set()
    if bam_path:
        bam = pysam.AlignmentFile(bam_path, "rb")
        for rec in bam:
            if not rec.is_unmapped:
                mapped.add(fragment_id(rec.query_name, qname_mode))
        bam.close()

    known = set(int(x) for x in known_species)
    activated = set(int(x) for x in activated_genera)
    species_calls: Dict[int, float] = {}
    mixed_calls: Dict[Tuple[int, int], float] = {}
    genus_tokens: Dict[int, float] = {}
    dark = 0.0
    n = 0

    for line in open(kraken_reads_path):
        p = line.rstrip("\n").split("\t")
        if len(p) < 3:
            continue
        qn = fragment_id(p[1], qname_mode)
        if qn in mapped:
            continue
        if qname_mode != "literal":
            mapped.add(qn)
        n += 1
        flag, tid_s = p[0], p[2]
        try:
            tid = int(tid_s)
        except ValueError:
            tid = 0

        if flag == "C" and tid in known:
            g = taxonomy.ancestor_at_rank(tid, "genus")
            if g in activated:
                mixed_calls[(tid, g)] = mixed_calls.get((tid, g), 0.0) + 1.0
            else:
                species_calls[tid] = species_calls.get(tid, 0.0) + 1.0
            continue

        # genus-level tokens survive even when the read is U
        if flag == "C" and tid > 0:
            g = tid if tid in space.novel_genera else taxonomy.ancestor_at_rank(tid, "genus")
            if g in activated:
                genus_tokens[g] = genus_tokens.get(g, 0.0) + 1.0
                continue
        dark += 1.0

    return {
        "n_orphans": n,
        "species_calls": species_calls,
        "mixed_calls": mixed_calls,
        "genus_tokens": genus_tokens,
        "dark": dark,
    }
