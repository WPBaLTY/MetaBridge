"""Output shared by the community and controlled benchmark commands."""

import csv
import json
import math
from contextlib import contextmanager
from dataclasses import asdict, fields
from pathlib import Path
from tempfile import TemporaryDirectory

from metabridge_core.taxon_function import GeneAnnotation


@contextmanager
def output_directory(destination: Path):
    """Publish a complete result directory on the same filesystem."""
    if destination.exists():
        raise FileExistsError(f"Output directory exists: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as temporary:
        stage = Path(temporary) / "result"
        stage.mkdir()
        yield stage
        if destination.exists():
            raise FileExistsError(f"Output directory exists: {destination}")
        stage.rename(destination)


def write_profile(result, directory):
    space = result.space
    roles = (
        ["KNOWN_SPECIES"] * len(space.known_species)
        + ["NOVEL_G"] * len(space.novel_genera)
        + ["NOVEL_F"] * len(space.novel_families)
        + ["DARK"]
    )
    mass = [float(value) for value in result.pi]
    if (
        len(mass) != len(space.nodes)
        or len(mass) != len(roles)
        or any(not math.isfinite(x) or x < 0 for x in mass)
        or not math.isclose(math.fsum(mass), 1, abs_tol=1e-9)
    ):
        raise ValueError("Invalid mixture weights returned by the model")
    with (directory / "spectrum.tsv").open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh, delimiter="\t", lineterminator="\n")
        writer.writerow(("state", "taxid", "weight"))
        for role, node, value in zip(roles, space.nodes, mass):
            writer.writerow(
                (role, "" if role == "DARK" else node, format(value, ".17g"))
            )
    with (directory / "contig_anchors.tsv").open(
        "w", encoding="utf-8", newline=""
    ) as fh:
        writer = csv.DictWriter(
            fh,
            delimiter="\t",
            lineterminator="\n",
            fieldnames=(
                "contig_id",
                "length",
                "weight",
                "species_frac",
                "best_pident",
                "route_layer",
                "route_reason",
                "taxid",
                "state",
                "posterior",
            ),
        )
        writer.writeheader()
        writer.writerows(result.contig_anchors)

    with (directory / "gene_annotations.tsv").open(
        "w", encoding="utf-8", newline=""
    ) as fh:
        writer = csv.DictWriter(
            fh,
            delimiter="\t",
            lineterminator="\n",
            fieldnames=[f.name for f in fields(GeneAnnotation)] + ["status"],
        )
        writer.writeheader()
        annotated = {a.qseqid for a in result.annotations}
        for annotation in result.annotations:
            writer.writerow({**asdict(annotation), "status": "scored"})
        for qseqid, (_, _, cid) in result.gene_coords.items():
            if qseqid not in annotated:
                host, probability = result.contig_host.get(cid, (None, None))
                writer.writerow(
                    dict(
                        qseqid=qseqid,
                        contig_id=cid,
                        host_taxon=host,
                        host_confidence=probability,
                        status="no_protein_evidence",
                    )
                )

    summary = {
        "module4_metrics": result.metrics["module4"],
        "qname_mode": result.stats["qname_mode"],
        "rebalance_source": result.stats.get("rebalance_source", "none"),
        "rebalance_constraint": result.stats.get("rebalance_constraint", "none"),
        "rebalance_vote_totals": result.stats.get("rebalance_vote_totals", {}),
        "fallback_pairs": result.stats["orphan_pairs"],
        "protein_rescued_pairs": result.stats["orphan_protein_scored"],
        "orphan_protein_unmatched_ids": result.stats["orphan_protein_unmatched_ids"],
        "em_converged": bool(result.metrics["em_converged"]),
        "em_iterations": int(result.metrics["em_iterations"]),
        "active_genus_taxids": sorted(
            int(g) for g in set(result.em.active_nodes).intersection(space.novel_genera)
        ),
        "modeled_pair_equivalents": math.fsum(
            float(o.weight) for o in result.observations
        ),
    }
    (directory / "fit.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
