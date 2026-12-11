"""Check published ledgers against a small artificial sample and a real BAM."""

import csv
import json

import pysam
import pytest

from metabridge_cli.profile_community import run
from metabridge_core.cli import main


@pytest.fixture
def prepared(tmp_path):
    """Two mapped segments, one unrecruited pair, three assembly references."""
    tax = tmp_path / "tax"
    tax.mkdir()
    nodes = [
        (1, 1, "no rank"),
        (2, 1, "family"),
        (10, 2, "genus"),
        (11, 10, "species"),
        (20, 2, "genus"),
        (21, 20, "species"),
    ]
    (tax / "nodes.dmp").write_text(
        "".join(f"{tid}\t|\t{parent}\t|\t{rank}\t|\t\n" for tid, parent, rank in nodes)
    )
    (tax / "names.dmp").write_text(
        "".join(
            f"{tid}\t|\tfixture_{tid}\t|\t\t|\tscientific name\t|\n"
            for tid, _, _ in nodes
        )
    )
    (tmp_path / "registry").write_text("species_taxid\n11\n21\n")
    contigs = [("covered", 1200), ("unrecruited", 1100), ("short", 20)]
    header = {
        "HD": {"VN": "1.6", "SO": "coordinate"},
        "SQ": [{"SN": name, "LN": length} for name, length in contigs],
    }
    bam = tmp_path / "recruitment.bam"
    with pysam.AlignmentFile(bam, "wb", header=header) as out:
        for flag, start, mate, template in [(99, 0, 100, 150), (147, 100, 0, -150)]:
            read = pysam.AlignedSegment(out.header)
            read.query_name = "joined"
            read.query_sequence = "A" * 50
            read.flag = flag
            read.reference_id = read.next_reference_id = 0
            read.reference_start, read.next_reference_start = start, mate
            read.mapping_quality = 60
            read.cigarstring = "50M"
            read.template_length = template
            out.write(read)
    pysam.index(str(bam))
    (tmp_path / "counts").write_text(pysam.idxstats(str(bam)))
    (tmp_path / "contigs").write_text(
        "C\tcovered\t11\t1200\t11:1166\n"
        "C\tunrecruited\t21\t1100\t21:1066\n"
        "U\tshort\t0\t20\t0:0\n"
    )
    (tmp_path / "pairs").write_text(
        "C\tjoined/1\t11\t50|50\t11:16 |:| 11:16\n"
        "C\torphan/1\t21\t50|50\t21:16 |:| 21:16\n"
    )
    genes = ["covered_1", "covered_2", "covered_3", "unrecruited_1"]
    (tmp_path / "genes").write_text(
        "".join(
            f">{gene} # {i * 100 + 1} # {i * 100 + 60} # 1 # ID={i}\n" + "A" * 20 + "\n"
            for i, gene in enumerate(genes)
        )
    )
    (tmp_path / "hits").write_text(
        "covered_1\tref|taxid:11\t99\t20\t50\t1e-10\n"
        "covered_2\tref|taxid:21\t99\t20\t50\t1e-10\n"
    )
    config = tmp_path / "sample.json"
    config.write_text(
        json.dumps(
            {
                "taxonomy": "tax",
                "reference_species": "registry",
                "kraken_contigs": "contigs",
                "kraken_reads": "pairs",
                "contig_counts": "counts",
                "bam": bam.name,
                "prodigal_faa": "genes",
                "diamond": "hits",
            }
        )
    )
    return config


def indexed_rows(path, key):
    with path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream, delimiter="\t"))
    lookup = {row[key]: row for row in rows}
    assert len(lookup) == len(rows)
    return lookup


def test_full_profile_contigs_and_gene_origins(prepared, tmp_path):
    output = tmp_path / "profile"
    main(["profile", "--config", str(prepared), "--output", str(output)])
    anchors = indexed_rows(output / "contig_anchors.tsv", "contig_id")
    assert set(anchors) == {"covered", "unrecruited", "short"}
    host = anchors["covered"]
    assert (host["taxid"], host["state"]) == ("11", "KNOWN_SPECIES")
    assert float(host["weight"]) == 1.0
    assert 0.5 < float(host["posterior"]) <= 1.0

    unsupported = anchors["unrecruited"]
    assert float(unsupported["weight"]) == 0.0
    assert (unsupported["taxid"], unsupported["state"]) == ("21", "KNOWN_SPECIES")
    missing = anchors["short"]
    assert missing["state"] == "UNMODELED"
    assert missing["route_reason"] == "missing_usable_kraken_kmers"
    assert missing["posterior"] == missing["taxid"] == ""

    genes = indexed_rows(output / "gene_annotations.tsv", "qseqid")
    assert set(genes) == {"covered_1", "covered_2", "covered_3", "unrecruited_1"}
    resident, conflict = genes["covered_1"], genes["covered_2"]
    assert resident["host_taxon"] == resident["gene_origin"] == "11"
    assert resident["hgt_flag"] == "False"
    assert conflict["status"] == "scored"
    assert (conflict["host_taxon"], conflict["gene_origin"]) == ("11", "21")
    assert conflict["hgt_flag"] == "True"
    assert 0.5 <= float(conflict["gene_confidence"]) <= 1.0
    assert float(conflict["host_confidence"]) == float(host["posterior"])
    for name in ("covered_3", "unrecruited_1"):
        no_hit = genes[name]
        assert no_hit["status"] == "no_protein_evidence"
        assert no_hit["host_taxon"] == anchors[no_hit["contig_id"]]["taxid"]
        assert (
            no_hit["gene_origin"]
            == no_hit["gene_confidence"]
            == no_hit["hgt_flag"]
            == ""
        )

    fit = json.loads((output / "fit.json").read_text())
    assert fit["modeled_pair_equivalents"] == 2.0
    metrics = fit["module4_metrics"]
    assert metrics["n_genes"] == 2
    assert metrics["n_conserved"] == 0
    assert metrics["n_hgt_flagged"] == 1
    assert metrics["hgt_fraction"] == 0.5


def test_literal_profile_requires_exact_join(prepared, tmp_path):
    output = tmp_path / "literal"
    with pytest.raises(ValueError, match="include all mapped read names"):
        run(prepared, output, qname_mode="literal")
    assert not output.exists()
    pairs = tmp_path / "pairs"
    pairs.write_text(pairs.read_text().replace("joined/1", "joined"))
    run(prepared, output, qname_mode="literal")
    fit = json.loads((output / "fit.json").read_text())
    assert fit["modeled_pair_equivalents"] == 2.0
    assert fit["module4_metrics"]["n_hgt_flagged"] == 1
