"""Local, single-sample orchestration of MetaBridge's paired-read evidence chain."""

import csv
import gzip
import os
import platform
import re
import shutil
import sys
from contextlib import ExitStack, contextmanager
from pathlib import Path

from .workflow_reference import normalize_fasta, normalize_hits, taxid_map
from .workflow_tools import (
    SERVER_INPUT,
    SERVER_OUTPUT,
    Executor,
    SpacePause,
    cpu_budget,
    digest,
    dump,
    ensure_space,
    lock,
    read_json,
    resolve_tools,
    server_mode,
    server_space,
    stamp,
    validate_destination,
)

BAM = "mapped.bam"
ANCHORS = "mapped_segments.tsv.gz"
KRAKEN_FILES = ("hash.k2d", "opts.k2d", "taxo.k2d")


def register_commands(subparsers):
    build = subparsers.add_parser(
        "build-db", help="Build a taxid-labelled DIAMOND protein database"
    )
    build.add_argument(
        "--proteins", type=Path, required=True, help="Protein FASTA or FASTA.gz"
    )
    build.set_defaults(func=build_db)
    run = subparsers.add_parser(
        "run", help="Profile paired FASTQs from assembly through inference"
    )
    for name in (
        "r1",
        "r2",
        "taxonomy",
        "reference-species",
        "kraken-db",
        "diamond-db",
    ):
        run.add_argument("--" + name, type=Path, required=True)
    run.add_argument(
        "--contigs",
        type=Path,
        help="Import an existing nucleotide FASTA (optionally .gz) and skip MEGAHIT",
    )
    run.add_argument(
        "--fastp", action="store_true", help="Filter reads first with fastp"
    )
    run.add_argument(
        "--resume", action="store_true", help="Reuse verified stages from this run"
    )
    run.add_argument(
        "--cleanup-bam",
        action="store_true",
        help="Remove recruitment BAM after verified inference",
    )
    run.add_argument(
        "--qname-mode",
        choices=("literal", "mate_normalized"),
        default="mate_normalized",
    )
    run.set_defaults(func=run_sample)
    run.add_argument("--orphan-blastx", action="store_true",
                     help="Translate and search only fragments with neither mate recruited")
    for parser in (build, run):
        parser.add_argument(
            "--taxid-map", type=Path, help="TSV with protein_id and species_taxid"
        )
        parser.add_argument(
            "--tool-inventory",
            type=Path,
            help="TSV or JSON executable inventory (default: PATH)",
        )
        parser.add_argument("--threads", type=int, default=16)
        parser.add_argument("--output", "--out", type=Path, required=True)


def checked_file(path):
    path = path.resolve(strict=True)
    if not path.is_file() or not path.stat().st_size:
        raise ValueError(f"Missing or empty input file: {path}")
    return path


def file_identity(path):
    return {"path": str(path), "bytes": path.stat().st_size, "sha256": digest(path)}


def safe_remove_work(path):
    if path.is_symlink():
        raise ValueError(f"Unexpected symbolic link: {path}")
    if path.exists():
        shutil.rmtree(path)


def pause_cleanup(ctx):
    safe_remove_work(ctx.root / ".pending")
    cleanup = {"utc": stamp(), "reason": "disk_pause", "files": {}}
    for step, names in (
        ("recruitment", (BAM, BAM + ".bai")),
        ("filtered", ("R1.fq.gz", "R2.fq.gz")),
    ):
        directory = ctx.root / step
        if not directory.is_dir() or not any((directory / n).exists() for n in names):
            continue
        receipt = read_json(directory / ".stage.json")
        cleanup["files"][step] = {n: receipt["outputs"][n] for n in names}
        dump(ctx.root / "pause_cleanup.json", cleanup)
        for name in names:
            (directory / name).unlink(missing_ok=True)
        # Archive the retained counts, anchors, QC reports and checksums. Resume
        # will publish a fresh, complete stage at the original path.
        archive = ctx.root / "paused" / step
        archive.parent.mkdir(exist_ok=True)
        if archive.exists():
            archive = archive.with_name(step + "-" + stamp().replace(":", "-"))
        directory.rename(archive)


@contextmanager
def workspace(args):
    destination = args.output.resolve()
    server = server_mode()
    initial = server_space() if server else None
    validate_destination(destination, args.threads)
    resume = getattr(args, "resume", False)
    kind = "sample" if hasattr(args, "r1") else "database"
    marker = destination / ".workflow.json"
    if resume:
        if not marker.is_file() or read_json(marker) != {"version": 1, "kind": kind}:
            raise ValueError("--resume requires a MetaBridge workflow output directory")
    elif destination.exists():
        raise FileExistsError(f"Output already exists: {destination}")
    with ExitStack() as stack:
        # Children keep the locks if the driver dies while a tool is still writing.
        lock_fds = []
        if server:
            SERVER_OUTPUT.mkdir(parents=True, exist_ok=True)
            lock_fds.append(stack.enter_context(lock(SERVER_OUTPUT / ".workflow.lock")))
        destination.mkdir(parents=True, exist_ok=resume)
        lock_fds.append(stack.enter_context(lock(destination / ".workflow.lock")))
        if not resume:
            dump(marker, {"version": 1, "kind": kind})
        ctx = Executor(destination, server, args.threads, lock_fds)
        if initial:
            ctx.log("disk", phase="task:start", **initial)
        owner = SERVER_OUTPUT / ".active_sample.json"
        try:
            if initial:
                ensure_space(initial["free_bytes"])
            if (
                server
                and owner.exists()
                and read_json(owner)["output"] != str(destination)
            ):
                other = Path(read_json(owner)["output"])
                if (
                    any(other.rglob("*.bam"))
                    or (other / ".pending").exists()
                    or (other / "filtered/R1.fq.gz").exists()
                ):
                    raise ValueError(f"Resume {other} and complete its cleanup first")
            if server:
                dump(owner, {"output": str(destination)})
            cpus = stack.enter_context(cpu_budget(args.threads))
            ctx.environment(cpus)
            ctx.space(kind + ":start")
            yield ctx
            ctx.space(kind + ":end")
        except BaseException as error:
            if server:
                final = server_space()
                ctx.log("disk", phase=kind + ":stopped", **final)
                if isinstance(error, SpacePause) or final["free_bytes"] < 80 * 1024**3:
                    pause_cleanup(ctx)
                    ctx.log("disk", phase="paused:after-cleanup", **server_space())
                    ensure_space(final["free_bytes"])
            raise
        finally:
            if (
                server
                and owner.exists()
                and read_json(owner)["output"] == str(destination)
            ):
                if (
                    not any(destination.rglob("*.bam"))
                    and not (destination / ".pending").exists()
                    and not (destination / "filtered/R1.fq.gz").exists()
                ):
                    owner.unlink()


def toolset(names, args, server):
    if server:
        registered = resolve_tools(names, SERVER_INPUT / "phase0/tool_inventory.tsv")
        if args.tool_inventory is None:
            return registered
    selected = resolve_tools(names, args.tool_inventory)
    if server:
        for name in selected:
            if not os.path.samefile(selected[name], registered[name]):
                raise ValueError(f"{name} does not match the server inventory")
    return selected


def build_db(args):
    src = checked_file(args.proteins)
    with workspace(args) as ctx:
        tools = toolset(["diamond"], args, ctx.server)
        work = ctx.root / ".pending"
        work.mkdir()
        try:
            mapping = taxid_map(args.taxid_map)
            fasta = work / "tagged.faa"
            count, species = normalize_fasta(src, fasta, mapping, ctx.tick)
            ctx.command(
                "diamond_makedb",
                [
                    [
                        tools["diamond"],
                        "makedb",
                        "--in",
                        fasta,
                        "--db",
                        work / "reference.dmnd",
                        "--threads",
                        args.threads,
                    ]
                ],
                work,
            )
            db = checked_file(work / "reference.dmnd")
            registry = work / "reference_species.tsv"
            registry.write_text(
                "species_taxid\n" + "".join(f"{v}\n" for v in species), encoding="utf-8"
            )
            manifest = {
                "proteins": file_identity(src),
                "input_count": count,
                "threads": args.threads,
                "diamond": file_identity(Path(tools["diamond"])),
                "database_sha256": digest(db),
                "reference_species_sha256": digest(registry),
            }
            if args.taxid_map:
                manifest["taxid_map"] = file_identity(checked_file(args.taxid_map))
            db.replace(ctx.root / db.name)
            registry.replace(ctx.root / registry.name)
            dump(ctx.root / "database.json", manifest)
        finally:
            safe_remove_work(work)


class Workflow:
    """A finished stage is a directory published together with its SHA256 receipt."""

    def __init__(self, ctx, args):
        self.ctx, self.args, self.root = ctx, args, ctx.root
        self.fq = [checked_file(args.r1), checked_file(args.r2)]
        if os.path.samefile(*self.fq):
            raise ValueError("Mate files must be distinct")
        if not args.fastp and len({p.suffix.lower() == ".gz" for p in self.fq}) != 1:
            raise ValueError("Kraken2 paired mates must use the same gzip compression")
        self.assembly_input = checked_file(args.contigs) if args.contigs else None
        if self.assembly_input and self.assembly_input.is_relative_to(self.root):
            raise ValueError("--contigs must be outside the current run directory")
        self.db, self.tax = args.kraken_db.resolve(), args.taxonomy.resolve()
        self.proteins = checked_file(args.diamond_db)
        self.registry = checked_file(args.reference_species)
        required = ["minimap2", "samtools", "prodigal", "kraken2", "diamond"]
        if self.assembly_input is None:
            required.append("megahit")
        if args.fastp:
            required.append("fastp")
        self.tools = toolset(required, args, ctx.server)
        refs = [checked_file(self.db / f) for f in KRAKEN_FILES]
        if "microsoft" in platform.release().lower():
            # WSL is reserved for small indices and downstream inference.
            memory = os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
            if sum(
                f.stat().st_size for f in refs
            ) + self.proteins.stat().st_size >= min(memory, 13 * 1024**3):
                raise ValueError(
                    "Reference databases exceed the local WSL small-reference budget"
                )
        inputs = [
            *self.fq,
            *refs,
            self.proteins,
            self.registry,
            *(checked_file(self.tax / f) for f in ("names.dmp", "nodes.dmp")),
        ]
        if args.taxid_map:
            inputs.append(checked_file(args.taxid_map))
        if args.tool_inventory:
            inputs.append(checked_file(args.tool_inventory))
        self.assembly_source = (
            file_identity(self.assembly_input) if self.assembly_input else None
        )
        from metabridge_core import __version__

        identity = {
            "schema": 2,
            "metabridge": __version__,
            "inputs": [file_identity(p) for p in inputs],
            "assembly_source": self.assembly_source,
            "tools": {k: file_identity(Path(v)) for k, v in self.tools.items()},
            "threads": args.threads,
            "fastp": args.fastp,
            "qname_mode": args.qname_mode,
            "orphan_blastx": getattr(args, "orphan_blastx", False),
        }
        manifest = self.root / "run.json"
        if args.resume and manifest.is_file():
            if identity != read_json(manifest):
                raise ValueError(
                    "Input, tool or workflow configuration changed since run.json"
                )
            safe_remove_work(self.root / ".pending")
        else:
            dump(manifest, identity)
        self.cleanup = (
            read_json(self.root / "cleanup.json")
            if (self.root / "cleanup.json").exists()
            else {}
        )
        self.steps = {}

    def stage(self, name, produce, outputs, empty=()):
        target = self.root / name
        if target.exists():
            receipt = read_json(target / ".stage.json")
            if receipt.get("name") != name or set(receipt["outputs"]) != set(outputs):
                raise ValueError(f"Invalid checkpoint for {name}")
            for file, sha in receipt["outputs"].items():
                artifact = target / file
                if (
                    name == "recruitment"
                    and file in (BAM, BAM + ".bai")
                    and not artifact.exists()
                    and self.cleanup.get("sha256", {}).get(file) == sha
                ):
                    continue
                if (
                    name == "filtered"
                    and not artifact.exists()
                    and self.cleanup.get("filtered_sha256", {}).get(file) == sha
                ):
                    continue
                if not artifact.is_file() or digest(artifact) != sha:
                    raise ValueError(
                        f"Checkpoint failed SHA256 verification: {artifact}"
                    )
            self.ctx.log("resume", step=name)
        else:
            pending = self.root / ".pending"
            pending.mkdir()
            try:
                produce(pending)
                for file in outputs:
                    f = pending / file
                    if not f.is_file() or (file not in empty and not f.stat().st_size):
                        raise ValueError(f"Missing or empty {name} output: {file}")
                receipt = {
                    "name": name,
                    "utc": stamp(),
                    "outputs": {f: digest(pending / f) for f in outputs},
                }
                dump(pending / ".stage.json", receipt)
                pending.rename(target)
            finally:
                safe_remove_work(pending)
        self.steps[name] = receipt["outputs"]
        return target

    def cmd(self, name, work, *argv, output=None):
        self.ctx.command(name, [[self.tools[argv[0]], *argv[1:]]], work, output)

    def filter_reads(self, work):
        self.cmd(
            "fastp",
            work,
            "fastp",
            "-i",
            self.fq[0],
            "-I",
            self.fq[1],
            "-o",
            work / "R1.fq.gz",
            "-O",
            work / "R2.fq.gz",
            "--thread",
            min(self.args.threads, 16),
            "--json",
            work / "fastp.json",
            "--html",
            work / "fastp.html",
        )

    def assemble(self, work):
        self.cmd(
            "megahit",
            work,
            "megahit",
            "-1",
            self.fq[0],
            "-2",
            self.fq[1],
            "-o",
            work / "build",
            "-t",
            self.args.threads,
            "--memory",
            "0.45",
            "--min-contig-len",
            "200",
        )
        (work / "build/final.contigs.fa").replace(work / "contigs.fa")
        safe_remove_work(work / "build")

    def import_contigs(self, work):
        """Validate records while copying into the stage. Preserve plain FASTA bytes."""
        source = self.assembly_input
        target = work / "contigs.fa"
        opener = gzip.open if source.suffix.lower() == ".gz" else open
        ids = set()
        bases = 0
        have_sequence = False
        with opener(source, "rb") as raw, target.open("xb") as out:
            for line_no, line in enumerate(raw, 1):
                self.ctx.tick()
                out.write(line)
                record = line.rstrip(b"\r\n")
                if not record.strip():
                    continue
                if record.startswith(b">"):
                    if ids and not have_sequence:
                        raise ValueError(f"Empty contig sequence before line {line_no}")
                    fields = record[1:].split(None, 1)
                    if not fields or fields[0] in ids:
                        raise ValueError(
                            f"Missing or duplicate contig ID at line {line_no}"
                        )
                    ids.add(fields[0])
                    have_sequence = False
                else:
                    if not ids or not re.fullmatch(
                        b"[ACGTURYSWKMBDHVNXacgturyswkmbdhvnx.-]+", record
                    ):
                        raise ValueError(
                            f"Invalid contig FASTA sequence at line {line_no}"
                        )
                    bases += len(record)
                    have_sequence = True
        if not have_sequence:
            raise ValueError(f"Missing contig sequence in {source}")
        # A plain FASTA must match its input receipt byte-for-byte. For .gz the
        # import has a separate, uncompressed digest in the assembly checkpoint.
        verified = target if opener is open else source
        if digest(verified) != self.assembly_source["sha256"]:
            raise ValueError(f"Contig input changed during import: {source}")
        self.ctx.log(
            "import_contigs", source=self.assembly_source, records=len(ids), bases=bases
        )

    def recruit(self, work):
        threads = self.args.threads
        bam = work / BAM
        # Four threads are reserved for sorting. The inherited CPU set also
        # bounds the shared pipeline, including view and tool-internal I/O.
        pipeline = [
            [
                self.tools["minimap2"],
                "-ax",
                "sr",
                "-t",
                max(1, threads - 4),
                self.contigs,
                *self.fq,
            ],
            [self.tools["samtools"], "view", "-F", "2308", "-u", "-"],
            [
                self.tools["samtools"],
                "sort",
                "-@",
                min(3, threads - 1),
                "-m",
                "768M",
                "-T",
                work / "sort",
                "-o",
                bam,
                "-",
            ],
        ]
        self.ctx.command("recruitment", pipeline, work)
        self.cmd("bam_index", work, "samtools", "index", "-@", threads - 1, bam)
        self.cmd(
            "contig_counts",
            work,
            "samtools",
            "idxstats",
            bam,
            output=work / "counts.tsv",
        )
        import pysam

        with (
            pysam.AlignmentFile(str(bam), "rb") as reads,
            gzip.open(work / ANCHORS, "wt", encoding="utf-8") as out,
        ):
            print("raw_qname\tcontig\tflag", file=out)
            for read in reads:
                self.ctx.tick()
                print(
                    read.query_name, read.reference_name, read.flag, sep="\t", file=out
                )

    def genes(self, work):
        self.cmd(
            "prodigal",
            work,
            "prodigal",
            "-i",
            self.contigs,
            "-p",
            "meta",
            "-a",
            work / "genes.faa",
            "-o",
            work / "genes.gff",
            "-f",
            "gff",
            "-q",
        )

    def classify(self, work, paired):
        argv = [
            "kraken2",
            "--db",
            self.db,
            "--threads",
            self.args.threads,
            "--confidence",
            "0",
            "--minimum-hit-groups",
            "2",
            "--output",
            work / "classifications.out",
            "--report",
            work / "report.tsv",
        ]
        if paired:
            if self.fq[0].suffix.lower() == ".gz":
                argv.append("--gzip-compressed")
            argv += ["--paired", *self.fq]
        else:
            argv += [self.contigs]
        self.cmd("kraken_pairs" if paired else "kraken_contigs", work, *argv)

    def align_proteins(self, work):
        raw = work / "raw.tsv"
        if (self.root / "genes/genes.faa").stat().st_size:
            self.cmd(
                "diamond",
                work,
                "diamond",
                "blastp",
                "--threads",
                self.args.threads,
                "--db",
                self.proteins,
                "--query",
                self.root / "genes/genes.faa",
                "--out",
                raw,
                "--tmpdir",
                work,
                "--sensitive",
                "--max-target-seqs",
                25,
                "--evalue",
                "1e-5",
                "--outfmt",
                6,
                "qseqid",
                "sseqid",
                "stitle",
                "pident",
                "length",
                "bitscore",
                "evalue",
            )
        else:
            raw.touch()
        with self.registry.open(encoding="utf-8-sig") as src:
            table = csv.DictReader(src, delimiter="\t")
            if "species_taxid" not in (table.fieldnames or ()):
                raise ValueError("Reference species registry requires species_taxid")
            species = {int(row["species_taxid"]) for row in table}
        stats = normalize_hits(
            raw,
            work / "hits.tsv",
            taxid_map(self.args.taxid_map),
            species,
            self.ctx.tick,
        )
        dump(work / "taxid_projection.json", stats)
        raw.unlink()

    def align_orphans(self, work):
        import pysam
        from itertools import zip_longest
        from .read_ids import fragment_id
        from .segment_ledger import mapped_segments

        ledger = self.root / "recruitment" / ANCHORS
        seen = {fragment_id(name) for name, _ in mapped_segments(ledger)}
        query, raw = work / "unrecruited.fa.gz", work / "raw.tsv"
        pairs = 0
        with (pysam.FastxFile(str(self.fq[0])) as first,
              pysam.FastxFile(str(self.fq[1])) as second, gzip.open(query, "wt") as out):
            for a, b in zip_longest(first, second):
                self.ctx.tick()
                if a is None or b is None or fragment_id(a.name) != fragment_id(b.name):
                    raise ValueError("FASTQ mate IDs or record counts disagree")
                name = fragment_id(a.name)
                if name in seen:
                    continue
                seen.add(name)
                sep = "_" if self.args.qname_mode == "literal" else "/"
                for mate, seq in enumerate((a.sequence, b.sequence), start=1):
                    print(f">{name}{sep}{mate}\n{seq}", file=out)
                pairs += 1
        del seen
        if pairs:
            self.cmd("orphan_blastx", work, "diamond", "blastx", "--threads", self.args.threads,
                     "--query", query, "--db", self.proteins, "--out", raw, "--tmpdir", work,
                     "--max-target-seqs", 25, "--evalue", "1e-5", "--outfmt", 6,
                     "qseqid", "sseqid", "stitle", "pident", "length", "bitscore", "evalue")
        else:
            raw.touch()
        with self.registry.open(encoding="utf-8-sig") as stream:
            species = {int(row["species_taxid"]) for row in csv.DictReader(stream, delimiter="\t")}
        checked = normalize_hits(raw, work / "hits.tsv", taxid_map(self.args.taxid_map), species, self.ctx.tick)
        dump(work / "summary.json", {"physical_orphan_fragments": pairs, **checked})
        query.unlink()
        raw.unlink()

    def infer(self, work):
        self.ctx.command(
            "sparse_profile",
            [
                [
                    sys.executable,
                    "-m",
                    "metabridge_core.cli",
                    "profile",
                    "--config",
                    self.root / "evidence.json",
                    "--output",
                    work / "result",
                    "--qname-mode",
                    self.args.qname_mode,
                    "--threads",
                    str(self.args.threads),
                ]
            ],
            work,
        )
        for part in (work / "result").iterdir():
            part.rename(work / part.name)
        (work / "result").rmdir()

    def restore_cleaned_inputs(self):
        """Regenerate intentional deletions only when a downstream stage must run."""
        if not self.cleanup:
            return
        recruitment = self.root / "recruitment"
        need_recruit = not recruitment.exists() or (
            not (self.root / "profile").exists() and not (recruitment / BAM).exists()
        )
        need_reads = (
            need_recruit
            or not (self.root / "kraken_reads").exists()
            or (getattr(self.args, "orphan_blastx", False) and not (self.root / "orphan_proteins").exists())
            or (self.assembly_input is None and not (self.root / "assembly").exists())
        )
        steps = [(recruitment, (BAM, BAM + ".bai"), "sha256", need_recruit)]
        if self.args.fastp:
            steps.append(
                (
                    self.root / "filtered",
                    ("R1.fq.gz", "R2.fq.gz"),
                    "filtered_sha256",
                    need_reads,
                )
            )
        for directory, temporary, key, needed in steps:
            if (
                not needed
                or not directory.exists()
                or all((directory / f).exists() for f in temporary)
            ):
                continue
            outputs = read_json(directory / ".stage.json")["outputs"]
            for file, sha in outputs.items():
                asset = directory / file
                if (
                    file in temporary
                    and not asset.exists()
                    and self.cleanup.get(key, {}).get(file) == sha
                ):
                    continue
                if not asset.is_file() or digest(asset) != sha:
                    raise ValueError(f"Checkpoint failed SHA256 verification: {asset}")
            for name in temporary:
                (directory / name).unlink(missing_ok=True)
            archive = (
                self.root
                / "restored"
                / (directory.name + "-" + stamp().replace(":", "-"))
            )
            archive.parent.mkdir(exist_ok=True)
            directory.rename(archive)
            self.ctx.log("regenerating_cleaned_inputs", stage=directory.name)

    def finish(self):
        self.restore_cleaned_inputs()
        if self.args.fastp:
            directory = self.stage(
                "filtered",
                self.filter_reads,
                ("R1.fq.gz", "R2.fq.gz", "fastp.json", "fastp.html"),
            )
            self.fq = [directory / "R1.fq.gz", directory / "R2.fq.gz"]
        assembly = self.import_contigs if self.assembly_input else self.assemble
        self.contigs = self.stage("assembly", assembly, ["contigs.fa"]) / "contigs.fa"
        recruitment = self.stage(
            "recruitment", self.recruit, (BAM, BAM + ".bai", "counts.tsv", ANCHORS)
        )
        genes = self.stage(
            "genes",
            self.genes,
            ("genes.faa", "genes.gff"),
            empty=("genes.faa", "genes.gff"),
        )
        outputs = ("classifications.out", "report.tsv")
        contigs = self.stage(
            "kraken_contigs", lambda d: self.classify(d, False), outputs
        )
        reads = self.stage("kraken_reads", lambda d: self.classify(d, True), outputs)
        hits = self.stage(
            "proteins",
            self.align_proteins,
            ("hits.tsv", "taxid_projection.json"),
            empty=("hits.tsv",),
        )
        evidence = {
            "taxonomy": self.tax,
            "reference_species": self.registry,
            "kraken_contigs": contigs / outputs[0],
            "kraken_reads": reads / outputs[0],
            "contig_counts": recruitment / "counts.tsv",
            "bam": recruitment / BAM,
            "prodigal_faa": genes / "genes.faa",
            "diamond": hits / "hits.tsv",
        }
        if getattr(self.args, "orphan_blastx", False):
            stage = self.stage("orphan_proteins", self.align_orphans, ("hits.tsv", "summary.json"), empty=("hits.tsv",))
            evidence["orphans_blastx"] = stage / "hits.tsv"
        dump(self.root / "evidence.json", {k: str(v) for k, v in evidence.items()})
        self.stage(
            "profile",
            self.infer,
            (
                "fit.json",
                "spectrum.tsv",
                "nomination.tsv",
                "contig_anchors.tsv",
                "gene_annotations.tsv",
            ),
        )
        if self.args.cleanup_bam or self.ctx.server or self.cleanup:
            self.cleanup_bam(recruitment)
        self.ctx.log("complete", profile=str(self.root / "profile"))

    def cleanup_bam(self, recruitment):
        outputs = self.steps["recruitment"]
        receipt = {
            "utc": stamp(),
            "status": "verified_before_deletion",
            "sha256": {f: outputs[f] for f in (BAM, BAM + ".bai")},
            "retained_sha256": {f: outputs[f] for f in ("counts.tsv", ANCHORS)},
            "profile_sha256": self.steps["profile"],
        }
        if self.args.fastp:
            receipt["filtered_sha256"] = {
                name: self.steps["filtered"][name] for name in ("R1.fq.gz", "R2.fq.gz")
            }
        path = self.root / "cleanup.json"
        temporary = [recruitment / name for name in receipt["sha256"]]
        temporary.extend(
            self.root / "filtered" / name for name in receipt.get("filtered_sha256", {})
        )
        if (
            self.cleanup.get("status") == "deleted"
            and all(
                self.cleanup.get(k) == v
                for k, v in receipt.items()
                if k.endswith("sha256")
            )
            and not any(f.exists() for f in temporary)
        ):
            return
        dump(path, receipt)
        for file in temporary:
            file.unlink(missing_ok=True)
        dump(path, dict(receipt, status="deleted", deleted_utc=stamp()))


def run_sample(args):
    with workspace(args) as ctx:
        Workflow(ctx, args).finish()
