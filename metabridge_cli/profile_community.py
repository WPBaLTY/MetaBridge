"""Fit a community mixture from prepared evidence and a reference species registry."""

import argparse
import csv
import gc
import json
import math
import re
from collections import Counter
from pathlib import Path

import pandas as pd
import pysam

from metabridge_core import (
    MetaBridgeConfig,
    MetaBridgeProfiler,
    Taxonomy,
    build_protein_features,
    read_diamond_hits,
    read_kraken_contigs,
    read_prodigal_coords,
)
from metabridge_core.read_ids import QNAME_MODES, fragment_id
from metabridge_core.segment_ledger import mapped_segments

from .profile_io import output_directory, write_profile

PARAMETERS = Path(__file__).with_name("community_parameters.json")

INPUTS = {
    "taxonomy",
    "reference_species",
    "kraken_contigs",
    "kraken_reads",
    "contig_counts",
    "bam",
    "prodigal_faa",
    "diamond",
}


def read_paths(config):
    entries = json.loads(config.read_text(encoding="utf-8"))
    required = INPUTS - {"bam"}
    optional = {"bam", "mapped_segments", "orphans_blastx", "reads_blastx", "orphan_id_map"}
    if (not isinstance(entries, dict) or not required <= entries.keys()
            or entries.keys() - required - optional
            or len({"bam", "mapped_segments"} & entries.keys()) != 1):
        raise ValueError("Expected evidence paths including exactly one of bam or mapped_segments")
    if "orphan_id_map" in entries and "orphans_blastx" not in entries:
        raise ValueError("orphan_id_map requires orphans_blastx")
    paths = {}
    for key, value in entries.items():
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"Expected a file or directory name for {key}")
        path = config.parent / value
        if key == "taxonomy":
            if not all((path / name).is_file() for name in ("nodes.dmp", "names.dmp")):
                raise ValueError("Taxonomy directory requires nodes.dmp and names.dmp")
        elif not path.is_file():
            raise FileNotFoundError(path)
        paths[key] = path
    return paths


def read_species(path, taxonomy):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = csv.DictReader(stream, delimiter="\t")
        if "species_taxid" not in (rows.fieldnames or []):
            raise ValueError("Reference registry requires the species_taxid column")
        ids = [int(row["species_taxid"]) for row in rows]
    if not ids or len(set(ids)) != len(ids):
        raise ValueError("Reference registry must contain distinct species")
    if any(taxonomy.rank.get(tid) != "species" for tid in ids):
        raise ValueError(
            "A reference taxid is absent or is not a species in the taxonomy"
        )
    return sorted(ids)


def check_recruitment(paths, qname_mode="mate_normalized"):
    """Check primary-segment counts and join Kraken pairs to recruited fragments."""
    counts = Counter()
    names = set()
    lengths = {}
    if "mapped_segments" in paths:
        for name, contig in mapped_segments(paths["mapped_segments"]):
            counts[contig] += 1
            names.add(fragment_id(name, qname_mode))
    else:
        with pysam.AlignmentFile(str(paths["bam"]), "rb") as bam:
            lengths = dict(zip(bam.references, bam.lengths))
            for read in bam:
                if read.is_unmapped or read.is_secondary or read.is_supplementary:
                    raise ValueError("The recruitment BAM requires mapped primary segments")
                counts[read.reference_name] += 1
                names.add(fragment_id(read.query_name, qname_mode))
    listed = set()
    with paths["contig_counts"].open(encoding="utf-8") as stream:
        for line in stream:
            cid, length, mapped, unmapped = line.rstrip("\n").split("\t")
            if int(unmapped) or (cid == "*" and int(mapped)):
                raise ValueError("Unexpected counts outside mapped primary segments")
            if cid == "*":
                continue
            if "mapped_segments" in paths:
                lengths[cid] = int(length)
            if (
                cid in listed
                or int(length) != lengths.get(cid)
                or int(mapped) != counts[cid]
            ):
                raise ValueError(f"BAM and idxstats disagree for {cid}")
            listed.add(cid)
    if listed != lengths.keys() or counts.keys() - listed:
        raise ValueError("BAM and idxstats have different contig sets")
    seen = set()
    with paths["kraken_reads"].open(encoding="utf-8") as stream:
        for line in stream:
            status, name, taxid, pair_length, _ = line.rstrip("\n").split("\t", 4)
            name = fragment_id(name, qname_mode)
            if (
                name in seen
                or not name
                or not re.fullmatch(r"[1-9]\d*\|[1-9]\d*", pair_length)
                or not (
                    (status == "C" and int(taxid) > 0)
                    or (status == "U" and int(taxid) == 0)
                )
            ):
                raise ValueError(f"Invalid paired classification: {name}")
            seen.add(name)
            names.discard(name)
    if not seen or names:
        raise ValueError("Paired classifications must include all mapped read names")
    listed.clear()
    with paths["kraken_contigs"].open(encoding="utf-8") as stream:
        for line in stream:
            _, cid, _, length, _ = line.rstrip("\n").split("\t", 4)
            if cid in listed or lengths.get(cid) != int(length):
                raise ValueError(
                    f"Contig classification and BAM references differ for {cid}"
                )
            listed.add(cid)
    if listed != lengths.keys():
        raise ValueError("Contig classifications must cover the BAM reference assembly")
    return lengths


def check_hits(path, coords, species):
    known = set(species)
    with path.open(encoding="utf-8") as stream:
        for i, line in enumerate(stream, 1):
            qid, subject, pid, length, score, expectation = line.rstrip("\n").split(
                "\t"
            )
            match = re.search(r"taxid:(\d+)", subject)
            if not match or int(match[1]) not in known or qid not in coords:
                raise ValueError(f"Unregistered protein subject or query in row {i}")
            if not (
                0 <= float(pid) <= 100
                and int(length) > 0
                and all(
                    math.isfinite(float(x)) and float(x) >= 0
                    for x in (score, expectation)
                )
            ):
                raise ValueError(f"Invalid protein alignment in row {i}")


def nominate(paths, species, taxonomy, cfg, lengths):
    """Count contigs meeting the genus-level DNA and protein support criteria."""
    genera = Counter(taxonomy.ancestor_at_rank(tid, "genus") for tid in species)
    coords = read_prodigal_coords(str(paths["prodigal_faa"]))
    if any(
        cid not in lengths or not 1 <= start <= end <= lengths[cid]
        for start, end, cid in coords.values()
    ):
        raise ValueError("A predicted gene has invalid coordinates for its contig")
    check_hits(paths["diamond"], coords, species)
    proteins = build_protein_features(
        read_diamond_hits(str(paths["diamond"]), species), coords, taxonomy, cfg
    )
    dna = read_kraken_contigs(str(paths["kraken_contigs"]), taxonomy, species, cfg)
    support = Counter()
    for cid, feature in dna.items():
        protein = proteins.get(cid)
        if not protein or not protein.genus_support or feature.species_frac >= 0.50:
            continue
        if not 65 <= protein.best_pident < 96.5 or protein.n_genes < 2:
            continue
        genus, top_score = max(protein.genus_support.items(), key=lambda item: item[1])
        total = sum(protein.genus_support.values())
        if genus and genera[genus] >= 2 and total > 0 and top_score / total >= 0.60:
            support[genus] += 1
    return [
        (g, genera[g], support[g])
        for g in sorted(g for g in genera if g and genera[g] >= 2)
    ]


def run(config, output, qname_mode="mate_normalized", threads=1):
    if threads < 1:
        raise ValueError("threads must be positive")
    paths = read_paths(config)
    taxonomy = Taxonomy.from_taxdump(str(paths["taxonomy"]))
    species = read_species(paths["reference_species"], taxonomy)
    parameters = json.loads(PARAMETERS.read_text(encoding="utf-8"))
    cfg = MetaBridgeConfig(**{**parameters, "qname_mode": qname_mode, "threads": threads})
    with output_directory(output) as stage:
        lengths = check_recruitment(paths, cfg.qname_mode)
        nominations = nominate(paths, species, taxonomy, cfg, lengths)
        gc.collect()
        with (stage / "nomination.tsv").open("w", encoding="utf-8", newline="") as fh:
            writer = csv.writer(fh, delimiter="\t", lineterminator="\n")
            writer.writerow(
                ("genus_taxid", "known_congeners", "supporting_contigs", "admitted")
            )
            for genus, count, support in nominations:
                writer.writerow((genus, count, support, int(support >= 3)))
        rows = [
            (
                f"REF_{tid}",
                tid,
                taxonomy.ancestor_at_rank(tid, "genus") or 0,
                taxonomy.family_of(tid) or 0,
                taxonomy.name_of(tid),
                "IN_DB",
                0.0,
            )
            for tid in species
        ]
        admitted = [g for g, _, support in nominations if support >= 3]
        rows.extend(
            (
                f"PSEUDO_G{g}",
                -1 - i,
                g,
                taxonomy.family_of(g) or 0,
                f"LATENT_GENUS_{g}",
                "GENUS_HOLDOUT",
                0.0,
            )
            for i, g in enumerate(admitted)
        )
        registry = pd.DataFrame(
            rows,
            columns=[
                "acc",
                "taxid",
                "genus_taxid",
                "family_taxid",
                "name",
                "role",
                "abund",
            ],
        )
        evidence = {
            k: str(v)
            for k, v in paths.items()
            if k not in {"reference_species", "taxonomy"}
        }
        result = MetaBridgeProfiler(registry, taxonomy, cfg, evidence).run()
        write_profile(result, stage)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path, required=True, help="JSON input file map"
    )
    parser.add_argument(
        "--output", type=Path, required=True, help="New result directory"
    )
    parser.add_argument("--qname-mode", choices=QNAME_MODES, default="mate_normalized")
    args = parser.parse_args()
    try:
        run(args.config, args.output, args.qname_mode)
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
