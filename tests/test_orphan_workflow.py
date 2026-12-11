from pathlib import Path
from types import SimpleNamespace
import gzip

import pytest
from metabridge_core.workflow import Workflow
from metabridge_core.orphan_protein import orphan_protein_counts
from metabridge_core.segment_ledger import load_orphan_map, mapped_segments


def test_aliases_compete_by_fragment_and_exclude_recruited(tmp_path):
    aliases = tmp_path / "aliases.tsv.gz"
    with gzip.open(aliases, "wt") as out:
        out.write("anonymous_id\tphysical_fragment_id\na\tr/1\nb\tr/2\nc\tm/2\n")
    hits = tmp_path / "orphan.tsv"
    hits.write_text("a\tprok|taxid:11\t96\t40\t51\t0\nb\tprok|taxid:12\t99\t50\t67\t0\n"
                    "c\tprok|taxid:11\t99\t50\t80\t0\n")
    got = orphan_protein_counts(hits, [3], [3], orphan_id_map=aliases, recruited={"m"},
                                genus_of={11:3, 12:3})
    assert got["assignments"] == {"r": ("known", 3)}
    assert got["assigned_species"] == {"r":12}
    assert got["n_pairs_scored"] == 1


def test_ambiguous_alias_and_invalid_segment_rejected(tmp_path):
    path = tmp_path / "map"
    path.write_text("anonymous_id\tphysical_fragment_id\na\tX\na\tY\n")
    with pytest.raises(ValueError):load_orphan_map(path)
    path.write_text("raw_qname\tcontig\tflag\nbad\tref\t4\n")
    with pytest.raises(ValueError):list(mapped_segments(path))


def test_workflow_translates_only_orphan_segments(tmp_path):
    wf=Workflow.__new__(Workflow);wf.root=tmp_path
    wf.ctx=SimpleNamespace(tick=lambda:None)
    wf.args=SimpleNamespace(qname_mode="mate_normalized",threads=1,taxid_map=None)
    wf.registry=tmp_path/"registry.tsv";wf.registry.write_text("species_taxid\n11\n")
    wf.proteins=tmp_path/"db.dmnd"
    rec=tmp_path/"recruitment";rec.mkdir()
    with gzip.open(rec/"mapped_segments.tsv.gz","wt") as out:
        out.write("raw_qname\tcontig\tflag\nM/2\tcontig\t128\n")
    wf.fq=[]
    for i in (1,2):
        p=tmp_path/f"r{i}";p.write_text("".join(f"@{s}/{i}\nACGT\n+\nIIII\n" for s in ("M","O","O")));wf.fq.append(p)
    work=tmp_path/"translate";work.mkdir()
    def fake(name, directory, *argv):
        assert name=="orphan_blastx" and "blastx" in argv
        with gzip.open(argv[argv.index("--query")+1],"rt") as inp:
            assert inp.read()==">O/1\nACGT\n>O/2\nACGT\n"
        (work/"raw.tsv").write_text("O/2\tprok_11_1\tprok_11_1\t99\t50\t88\t0\n")
    wf.cmd=fake
    wf.align_orphans(work)
    assert (work/"hits.tsv").read_text().startswith("O/2\tprok_11_1|taxid:11")
    assert not (work/"unrecruited.fa.gz").exists()

