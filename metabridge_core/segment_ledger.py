"""Losslessly replay primary recruitment records retained after BAM cleanup."""
import csv
import gzip
from pathlib import Path


def open_text(path):
    return gzip.open(path, "rt", encoding="utf-8") if Path(path).suffix == ".gz" else open(path, encoding="utf-8")


def mapped_segments(path):
    with open_text(path) as src:
        reader = csv.reader(src, delimiter="\t")
        if next(reader, []) != ["raw_qname", "contig", "flag"]:
            raise ValueError("Invalid mapped-segment ledger header")
        for name, contig, raw_flag in reader:
            if not name or not contig or contig == "*" or int(raw_flag) & 2308:
                raise ValueError("Invalid primary mapped segment in recruitment ledger")
            yield name, contig


def load_orphan_map(path):
    if not path:
        return {}
    mapping = {}
    with open_text(path) as src:
        reader = csv.reader(src, delimiter="\t")
        if next(reader, []) != ["anonymous_id", "physical_fragment_id"]:
            raise ValueError("Expected anonymous_id and physical_fragment_id")
        for alias, fragment in reader:
            if not alias or not fragment or mapping.setdefault(alias, fragment) != fragment:
                raise ValueError(f"Ambiguous or missing orphan mapping: {alias!r}")
    return mapping

