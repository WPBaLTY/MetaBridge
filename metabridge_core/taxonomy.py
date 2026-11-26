"""NCBI taxonomy helpers: lineage queries, rank projection, LCA."""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence


@dataclass
class Taxonomy:
    parent: Dict[int, int]
    rank: Dict[int, str]
    name: Dict[int, str]
    children: Dict[int, List[int]]

    @classmethod
    def from_taxdump(cls, taxdir: str) -> "Taxonomy":
        parent, rank, name = {}, {}, {}
        with open(os.path.join(taxdir, "nodes.dmp")) as f:
            for line in f:
                p = line.split("\t|\t")
                tid = int(p[0])
                parent[tid] = int(p[1])
                rank[tid] = p[2].strip()
        with open(os.path.join(taxdir, "names.dmp")) as f:
            for line in f:
                p = line.split("\t|\t")
                if len(p) >= 4 and p[3].strip().strip("|").strip() == "scientific name":
                    name[int(p[0])] = p[1]
        children: Dict[int, List[int]] = {}
        for child, par in parent.items():
            children.setdefault(par, []).append(child)
        return cls(parent=parent, rank=rank, name=name, children=children)

    # ---------------- lineage ----------------
    def lineage(self, tid: int, max_depth: int = 64) -> List[int]:
        out, seen = [], set()
        while tid in self.parent and tid not in seen and len(out) < max_depth:
            out.append(tid)
            if self.parent[tid] == tid:
                break
            seen.add(tid)
            tid = self.parent[tid]
        return out

    def ancestor_at_rank(self, tid: int, rank_name: str) -> Optional[int]:
        for t in self.lineage(tid):
            if self.rank.get(t) == rank_name:
                return t
        return None

    def genera_in_lineage(self, tid: int, genus_set: Iterable[int]) -> List[int]:
        gs = set(genus_set)
        return [t for t in self.lineage(tid) if t in gs]

    def family_of(self, genus_tid: int) -> Optional[int]:
        return self.ancestor_at_rank(genus_tid, "family")

    def lca(self, taxids: Sequence[int]) -> int:
        if not taxids:
            return 1
        paths = [self.lineage(t) for t in taxids]
        lca = paths[0][0]
        for depth in range(1, min(len(p) for p in paths)):
            candidates = {p[depth] for p in paths}
            if len(candidates) == 1:
                lca = candidates.pop()
            else:
                break
        return lca

    def is_descendant_of(self, tid: int, ancestor: int) -> bool:
        return ancestor in self.lineage(tid)

    def name_of(self, tid: int) -> str:
        return self.name.get(tid, f"taxid_{tid}")
