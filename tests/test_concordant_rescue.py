"""Species rescue and fragment-equivalent shares on a small taxonomic tree."""
from dataclasses import replace

import numpy as np
import pytest

from metabridge_core.config import MetaBridgeConfig
from metabridge_core.likelihood import (
    TaxaSpace, build_likelihood, build_protein_features, parse_kraken_contig_line,
    read_kraken_contigs, route_contig,
)
from metabridge_core.rebalance import rebalance_pi, within_genus_shares_from_contig_and_orphan
from metabridge_core.taxonomy import Taxonomy


TAX = Taxonomy(
    parent={1: 1, 2: 1, 10: 2, 11: 10, 12: 10, 111: 11, 121: 12, 20: 2, 201: 20},
    rank={1: "no rank", 2: "family", 10: "genus", 11: "species group", 12: "species group",
          111: "species", 121: "species", 20: "genus", 201: "species"},
    name={}, children={},
)
CFG = MetaBridgeConfig()
REF = [111, 121, 201]
KMER = "111:10 11:10 10:30 121:2 12:3 2:5 201:4 0:36"


def dna(runs=KMER):
    return parse_kraken_contig_line("C\tc\t111\t1000\t" + runs, TAX, REF, CFG)


def prot(hits, predicted=None):
    if predicted is None:
        predicted = len(hits)
    coords = {f"c_{i}": (100*i, 100*i+90, "c") for i in range(predicted)}
    return build_protein_features({f"c_{i}": v for i, v in enumerate(hits)}, coords, TAX, CFG)["c"]


def decision(feature, proteins, config=CFG, refs=REF):
    return route_contig(feature, proteins, TaxaSpace(refs, [], []), TAX, config)


def test_clade_fractions_use_only_own_ancestors(tmp_path):
    f = dna()
    assert f.genus_clade_kmer_frac == {111: .50, 121: .35, 201: .04}
    assert f.species_frac == .16
    assert f.family_kmer_frac == .05
    path = tmp_path / 'kraken.out'
    path.write_text("C\tc\t111\t1000\t"+KMER+"\nC\td\t111\t1000\t"+KMER+"\n")
    two = read_kraken_contigs(path, TAX, iter(REF), CFG)
    assert two["c"].genus_clade_kmer_frac == two["d"].genus_clade_kmer_frac == f.genus_clade_kmer_frac


def test_species_rescue_and_specific_likelihood():
    f = dna()
    p = prot([{111:(150,98.0), 121:(60,99.0)}])
    d = decision(f,p)
    assert (d.layer,d.reason,d.node)==("species","concordant_clade_species_rescue",111)
    assert p.specific_high_identity_species == {111}
    assert p.median_pident == 98.0 and p.best_pident == 99.0
    space=TaxaSpace(REF, [], [])
    row=build_likelihood(f,p,d,space,CFG)
    assert row[space.idx(121)] == row[space.idx(201)] < row[space.idx(111)]
    assert np.isclose(row.sum(),1)
    assert decision(f,p,replace(CFG,enable_concordant_species_rescue=False)).layer != "species"
    assert decision(f,p,refs=[111,111,201]).layer != "species"
    assert decision(f,p,refs=[111,10,11]).layer != "species"
    weak = dna("111:10 11:10 10:15 121:2 12:3 2:5 201:4 0:51")
    assert decision(weak, p).layer != "species"
    assert decision(weak, p, replace(CFG, concordant_rescue_min_clade_frac=.35)).layer == "species"


@pytest.mark.parametrize("f,proteins",[
    (dna("111:9 11:70 0:21"), prot([{111:(400,100)}])),
    (dna("111:10 2:30 12:30 0:30"), prot([{111:(400,100)}])),
    (dna("111:12 121:12 10:30 0:46"), prot([{111:(400,100)}])),
    (replace(dna(),counts={121:9}),prot([{111:(400,100)}])),
    (dna(),prot([{111:(149.99,100)}])),
    (dna(),prot([{111:(300,97.99)}])),
    (dna(),prot([{111:(300,100),121:(291,100)}])),
    (dna(),prot([{111:(300,100),121:(300,100)}])),
    (dna(),prot([{121:(300,100)}])),
    (dna(),prot([{111:(300,90),121:(30,100)}])),
    (dna(),prot([{111:(300,100)}, {111:(299,94)}, {111:(299,93)}])),
])
def test_rejects_incomplete_concordance(f,proteins):
    assert decision(f,proteins).reason != "concordant_clade_species_rescue"


def test_single_gene_rule_uses_predicted_count():
    hits=[{111:(80,97)}]
    assert decision(dna(),prot(hits)).layer!="species"
    two=prot(hits, predicted=2)
    assert two.n_genes==1 and two.n_predicted_genes==2 and two.median_pident==97
    assert decision(dna(),two).reason=="concordant_clade_species_rescue"
    assert decision(dna(),two,replace(CFG,concordant_rescue_min_scored_genes=2)).layer!="species"


def test_clade_orphan_shares_use_one_weight_per_contig_and_per_fragment():
    genus_of={111:10,121:10,201:20}
    features={"a":prot([{111:(300,99)}]*5),"b":prot([{121:(230,92)}]),
              "inactive":prot([{201:(140,99)}]),"unmapped":prot([{121:(200,99)}])}
    weights={"a":10.0,"b":4.0,"inactive":100.0,"unmapped":0.0}
    shares=within_genus_shares_from_contig_and_orphan(features,weights,{10},genus_of,
                        {10:4},{10:2},orphan_known_species={121:4})
    assert shares=={10:{111:.5,121:.2,"NOVEL":.3}}
    space=TaxaSpace(REF,[10],[])
    original=np.array([.2,.1,.4,.2,.1])
    out=rebalance_pi(original,space,shares,TAX,preserve_genus_total=True)
    assert np.allclose(out,[.25,.1,.4,.15,.1])
    assert np.array_equal(out[[2,4]],original[[2,4]])


def test_no_evidence_and_unresolved_known_orphans():
    genus_of={111:10,121:10,201:20}
    assert within_genus_shares_from_contig_and_orphan({}, {}, [10], genus_of, {}, {}) == {}
    shares=within_genus_shares_from_contig_and_orphan({}, {}, [10], genus_of, {10:6}, {10:2})
    assert shares[10]=={111:3/8,121:3/8,"NOVEL":2/8}
    with pytest.raises(ValueError):
        within_genus_shares_from_contig_and_orphan({}, {}, [10], genus_of, {10:3}, {}, orphan_known_species={111:4})


def test_protein_redistribution_cannot_inflate_any_named_species():
    space = TaxaSpace(REF, [10], [])
    before = np.array([.15, .001, .20, .449, .20])
    votes = {10: {111: .4, 121: .5, "NOVEL": .1}}
    after = rebalance_pi(before, space, votes, TAX, cap_known_at_em=True)
    assert np.allclose(after, before)
    assert np.allclose(before.sum(), after.sum())
    reduced = rebalance_pi(before, space, {10: {"NOVEL": 1}}, TAX, cap_known_at_em=True)
    assert reduced[space.idx(111)] == reduced[space.idx(121)] == 0
    assert np.isclose(reduced[space.idx(10)], .6)
    assert np.array_equal(before, [.15, .001, .20, .449, .20])
    mixed = rebalance_pi(before, space, {10:{111:.1,121:.8,"NOVEL":.1}}, TAX, cap_known_at_em=True)
    assert np.allclose(mixed, [.06,.001,.20,.539,.20])
    full = rebalance_pi(before, space, votes, TAX)
    assert np.allclose(full,[.24,.30,.20,.06,.20])


def test_fragment_weight_attenuates_proposals_and_zero_orphans_preserve_em():
    features = {"known": prot([{111:(300,99)}]), "novel": prot([{121:(230,92)}])}
    shares, totals = within_genus_shares_from_contig_and_orphan(
        features, {"known":10,"novel":4}, {10}, {111:10,121:10}, {10:4}, {10:2},
        orphan_known_species={121:4}, return_vote_totals=True)
    assert totals == {10:(14,6)}
    space = TaxaSpace(REF,[10],[])
    before = np.array([.4,.1,.1,.3,.1])
    full = rebalance_pi(before,space,shares,TAX,cap_known_at_em=True)
    mixed = rebalance_pi(before,space,shares,TAX,cap_known_at_em=True,update_weights={10:.3})
    assert np.allclose(mixed, .7*before+.3*full)
    assert np.allclose(rebalance_pi(before,space,shares,TAX,cap_known_at_em=True,update_weights={10:0}), before)
    assert np.isclose(mixed.sum(),before.sum())

