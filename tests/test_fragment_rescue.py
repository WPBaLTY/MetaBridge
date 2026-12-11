"""A fragment can contribute to recruitment, translated rescue, or Kraken fallback."""

import pandas as pd
import pysam
import pytest

from metabridge_core import MetaBridgeConfig, MetaBridgeProfiler, Taxonomy
from metabridge_core.read_ids import fragment_id


def test_fragment_id_preserves_non_mate_suffixes():
    assert fragment_id("run_1.2/2 comment") == "run_1.2"
    assert fragment_id("run_1.2") == "run_1.2"
    assert fragment_id("run_1.2/2 comment", "literal") == "run_1.2/2 comment"
    with pytest.raises(ValueError):
        MetaBridgeConfig(qname_mode="typo")


def test_protein_rescue_only_owns_identifiable_unrecruited_pairs(tmp_path):
    tax = Taxonomy(
        {1: 1, 3: 1, 11: 3}, {1: "no rank", 3: "genus", 11: "species"}, {}, {}
    )
    registry = pd.DataFrame(
        [dict(taxid=11, genus_taxid=3, name="reference", role="IN_DB", abund=1)]
    )
    paths = {}
    tables = {
        "kraken_contigs": "C\tc1\t11\t100\t11:69\n",
        "contig_counts": "c1\t100\t1\t0\n",
        "kraken_reads": "".join(
            f"U\t{name}/2 note\t0\t50|50\t0:20\n"
            for name in ("recruited", "rescued", "unassigned")
        ),
        "prodigal_faa": "",
        "diamond": "",
        "orphans_blastx": "".join(
            f"{name}\tref|genus:3\t99\t50\t60\t0\n"
            for name in ("rescued/1", "rescued/2", "recruited/2", "unmatched")
        ),
    }
    for key, contents in tables.items():
        paths[key] = str(tmp_path / key)
        (tmp_path / key).write_text(contents)
    paths["bam"] = str(tmp_path / "mapped.bam")
    with pysam.AlignmentFile(
        paths["bam"], "wb", header={"SQ": [{"SN": "c1", "LN": 100}]}
    ) as bam:
        read = pysam.AlignedSegment()
        read.query_name = "recruited/1"
        read.query_sequence = "A" * 50
        read.reference_id, read.reference_start = 0, 0
        read.cigarstring = "50M"
        bam.write(read)
    result = MetaBridgeProfiler(registry, tax, MetaBridgeConfig(), paths).run()
    assert result.stats["orphan_pairs"] == 2
    assert result.stats["orphan_protein_scored"] == 1
    assert result.stats["orphan_protein_unmatched_ids"] == 1
    assert {o.name: o.weight for o in result.observations} == {
        "c1": 0.5,
        "orphan_protknown_3": 1.0,
        "orphan_dark": 1.0,
    }
    assert not result.em.gamma_materialized

    (tmp_path / "orphans_blastx").write_text("orphan_1\tref|genus:3\t99\t50\t60\t0\n")
    with pytest.warns(RuntimeWarning, match="orphan_id_map"):
        unmapped = MetaBridgeProfiler(registry, tax, MetaBridgeConfig(), paths).run()
    assert unmapped.stats["orphan_protein_scored"] == 0
    paths["orphan_id_map"] = str(tmp_path / "orphan_map.tsv")
    (tmp_path / "orphan_map.tsv").write_text("anonymous_id\tphysical_fragment_id\norphan_1\trescued\n")
    paths.pop("bam")
    paths["mapped_segments"] = str(tmp_path / "mapped.tsv")
    (tmp_path / "mapped.tsv").write_text("raw_qname\tcontig\tflag\nrecruited/1\tc1\t0\n")
    restored = MetaBridgeProfiler(registry, tax, MetaBridgeConfig(), paths).run()
    assert restored.stats["orphan_protein_scored"] == 1
    assert {o.name: o.weight for o in restored.observations} == {o.name: o.weight for o in result.observations}
