"""Normalize DIAMOND sequence identifiers without guessing a species taxid."""

import csv
import gzip
import re
from pathlib import Path

TAXID = re.compile(r"(?<![A-Za-z0-9_])taxid:(\d+)(?=$|[|\s;,])")
KRAKEN_ID = re.compile(r"(?:^|[|\s])kraken:taxid\|(\d+)(?:$|[|\s])")
PROK_ID = re.compile(r"prok_([0-9]+)_([0-9]+)")


def taxid_map(filename):
    if not filename:
        return {}
    mapped = {}
    path = Path(filename)
    opener = gzip.open if path.suffix.lower() == ".gz" else open
    with opener(path, "rt", encoding="utf-8-sig", newline="") as src:
        table = csv.DictReader(src, delimiter="\t")
        if not {"protein_id", "species_taxid"} <= set(table.fieldnames or ()):
            raise ValueError("Taxid map requires protein_id and species_taxid")
        for record in table:
            name, tid = record["protein_id"], int(record["species_taxid"])
            # The representative library encodes its own mapping in each ID.
            # Even an explicitly supplied map for that library needs no RAM per row.
            encoded = PROK_ID.fullmatch(name or "")
            if encoded and tid > 0 and int(encoded.group(1)) == tid:
                continue
            if encoded:
                raise ValueError(f"Conflicting species mapping for {name}")
            if not name or tid <= 0 or mapped.setdefault(name, tid) != tid:
                raise ValueError(f"Invalid/conflicting species mapping for {name}")
    return mapped


def tagged(title, mapping, *, subject_id=None):
    fields = (title.strip() or subject_id or "").split(maxsplit=1)
    if not fields:
        raise ValueError("Empty protein identifier")
    name = subject_id or fields[0]
    labels = title if not subject_id else f"{subject_id} {title}"
    values = {int(i) for i in TAXID.findall(labels)}
    values.update(int(i) for i in KRAKEN_ID.findall(labels))
    for ident in (name, fields[0]):
        encoded = PROK_ID.fullmatch(ident.partition("|taxid:")[0])
        if encoded:
            values.add(int(encoded.group(1)))
        if ident in mapping:
            values.add(mapping[ident])
    if "taxid:" in TAXID.sub("", labels):
        raise ValueError(f"Malformed taxid label on protein {name}")
    if len(values) != 1 or next(iter(values)) < 1:
        raise ValueError(
            f"Missing or ambiguous species taxid for protein {name}; supply --taxid-map"
        )
    tid = values.pop()
    return (name if TAXID.search(name) else f"{name}|taxid:{tid}"), tid


def normalize_fasta(src, dst, mapping, check):
    opener = gzip.open if src.suffix.lower() == ".gz" else open
    species = set()
    proteins, residues = 0, 0
    with (
        opener(src, "rt", encoding="utf-8") as raw,
        dst.open("w", encoding="utf-8", newline="\n") as out,
    ):
        for line in raw:
            check()
            if line.startswith(">"):
                if proteins and not residues:
                    raise ValueError("Empty reference protein sequence")
                name, tid = tagged(line[1:].strip(), mapping)
                species.add(tid)
                proteins += 1
                residues = 0
                print(">" + name, file=out)
            elif line.strip():
                if not proteins:
                    raise ValueError("Protein sequence before FASTA header")
                residues += len(line.strip())
                print(line.strip(), file=out)
    if not proteins or not residues:
        raise ValueError("Missing reference protein sequence")
    return proteins, sorted(species)


def normalize_hits(src, dst, mapping, registry, check):
    kept = excluded = 0
    with (
        src.open(encoding="utf-8") as raw,
        dst.open("w", encoding="utf-8", newline="\n") as out,
    ):
        for i, line in enumerate(raw, 1):
            check()
            fields = line.rstrip("\r\n").split("\t")
            if len(fields) == 7:
                # qseqid, sseqid, stitle and four numeric alignment fields.
                subject_id = fields.pop(1)
            elif len(fields) == 6:
                subject_id = None
            else:
                raise ValueError(f"Expected six or seven DIAMOND columns at row {i}")
            fields[1], tid = tagged(fields[1], mapping, subject_id=subject_id)
            if tid in registry:
                print("\t".join(fields), file=out)
                kept += 1
            else:
                excluded += 1
    return {"included": kept, "outside_reference_registry": excluded}
