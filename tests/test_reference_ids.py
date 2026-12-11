import gzip

import pytest

from metabridge_core.likelihood import read_diamond_hits
from metabridge_core.workflow_reference import normalize_hits, tagged, taxid_map


def test_inline_reference_identifiers(tmp_path):
    mapping_path = tmp_path / "reference.tsv.gz"
    with gzip.open(mapping_path, "wt") as handle:
        handle.write("protein_id\tspecies_taxid\nprok_562_1\t562\nacc123\t562\n")
    mapping = taxid_map(mapping_path)
    assert mapping == {"acc123": 562}
    assert tagged("prok_562_1", {}) == ("prok_562_1|taxid:562", 562)
    raw = tmp_path / "raw.tsv"
    raw.write_text(
        "q1\tprok_562_123\tprotein description\t94\t71\t80\t0\n"
        "q2\tacc123\tacc123 title taxid:562\t96\t66\t82\t0\n"
        "q3\tprok_562_4|taxid:562\t92\t50\t83\t0\n"
        "q4\tprok_561_1\tdesc\t94\t71\t80\t0\n"
    )
    out = tmp_path / "hits.tsv"
    assert normalize_hits(raw, out, mapping, {562}, lambda: None) == {
        "included": 3, "outside_reference_registry": 1
    }
    assert all(len(line.split("\t")) == 6 for line in out.read_text().splitlines())
    assert read_diamond_hits(str(out), [562]) == {
        "q1": {562: (80, 94)}, "q2": {562: (82, 96)}, "q3": {562: (83, 92)}
    }


@pytest.mark.parametrize("name", ["prok_0_1", "prok_562_x", "prok_562_1extra", "exprok_562_1"])
def test_invalid_inline_identifier(name):
    with pytest.raises(ValueError):
        tagged(name, {})


def test_disagreeing_taxids_fail(tmp_path):
    with pytest.raises(ValueError):
        tagged("title taxid:561", {}, subject_id="prok_562_1")
    with pytest.raises(ValueError):
        tagged("prok_562_1|taxid:561", {})
    p = tmp_path / "map.tsv.gz"
    with gzip.open(p, "wt") as out:
        out.write("protein_id\tspecies_taxid\nprok_562_1\t561\n")
    with pytest.raises(ValueError):
        taxid_map(p)
