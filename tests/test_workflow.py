"""Stage transactions use test doubles; the separate Linux smoke uses native tools."""

import argparse
import gzip
import json
import os
import sys
from pathlib import Path

import pytest

from metabridge_core import workflow as wf
from metabridge_core.workflow_reference import normalize_fasta, normalize_hits, tagged
from metabridge_core.workflow_tools import (
    Executor,
    SpacePause,
    digest,
    ensure_space,
    resolve_tools,
)


def parse(*args):
    parser = argparse.ArgumentParser()
    wf.register_commands(parser.add_subparsers(required=True))
    return parser.parse_args([str(arg) for arg in args])


def test_inventory_modes(tmp_path, monkeypatch):
    binary = str(Path(sys.executable).absolute())
    tsv = tmp_path / "tools.tsv"
    tsv.write_text(
        "tool\tabsolute_path\tobserved_version\tstatus\n"
        f"diamond\t{binary}\t1\tversion_invocation_pass\n"
    )
    assert resolve_tools(["diamond"], tsv) == {"diamond": binary}
    inventory = tmp_path / "inventory.json"
    for payload in ({"diamond": binary}, [dict(tool="diamond", absolute_path=binary)]):
        inventory.write_text(json.dumps(payload))
        assert resolve_tools(["diamond"], inventory) == {"diamond": binary}
    with pytest.raises(ValueError, match="Missing"):
        resolve_tools(["kraken2"], inventory)
    monkeypatch.setattr(wf.shutil, "which", lambda n: binary)
    assert resolve_tools(["diamond"], None) == {"diamond": binary}


def test_reference_and_hit_projection(tmp_path):
    source, fasta = tmp_path / "raw", tmp_path / "out"
    source.write_text(">p1|taxid:10\nMA\n>p2 desc\nMG\n>p3 kraken:taxid|14\nMA\n")
    assert normalize_fasta(source, fasta, {"p2": 12}, lambda: None) == (3, [10, 12, 14])
    assert ">p2|taxid:12\n" in fasta.read_text()
    with pytest.raises(ValueError, match="ambiguous"):
        tagged("p1|taxid:2|taxid:4", {})
    with pytest.raises(ValueError, match="Malformed"):
        tagged("p1|taxid:xx", {"p1": 10})
    source.write_text("g2\tp2 title\t99\t2\t4\t0\ng1\tp1|taxid:10\t95\t3\t9\t0\n")
    got = normalize_hits(source, fasta, {"p2": 12}, {12}, lambda: None)
    assert got == {"included": 1, "outside_reference_registry": 1}
    assert fasta.read_text() == "g2\tp2|taxid:12\t99\t2\t4\t0\n"
    with pytest.raises(ValueError, match="Missing"):
        normalize_hits(source, fasta, {}, {12}, lambda: None)


def test_guard_at_exact_boundary():
    ensure_space(80 * 1024**3)
    with pytest.raises(SpacePause):
        ensure_space(80 * 1024**3 - 1)


def test_upstream_process_failure_is_not_hidden(tmp_path):
    run = Executor(tmp_path, False, 2)
    with pytest.raises(RuntimeError, match="upstream"):
        run.command(
            "upstream",
            [
                [sys.executable, "-c", "raise SystemExit(42)"],
                [sys.executable, "-c", "import sys; sys.stdin.buffer.read()"],
            ],
            tmp_path,
        )
    events = [
        json.loads(line)
        for line in (tmp_path / "events.jsonl").read_text().splitlines()
    ]
    assert events[-1]["exit_codes"][0] == 42


@pytest.fixture
def sample(tmp_path):
    for name in (
        "R1.fq",
        "R2.fq",
        "nodes.dmp",
        "names.dmp",
        "reference.dmnd",
        *wf.KRAKEN_FILES,
    ):
        (tmp_path / name).write_bytes(name.encode())
    (tmp_path / "species.tsv").write_text("species_taxid\n12\n")
    inventory = tmp_path / "tools.json"
    inventory.write_text(
        json.dumps(
            dict.fromkeys(
                (
                    "fastp",
                    "megahit",
                    "minimap2",
                    "samtools",
                    "prodigal",
                    "kraken2",
                    "diamond",
                ),
                sys.executable,
            )
        )
    )
    return parse(
        "run",
        "--r1",
        tmp_path / "R1.fq",
        "--r2",
        tmp_path / "R2.fq",
        "--taxonomy",
        tmp_path,
        "--reference-species",
        tmp_path / "species.tsv",
        "--kraken-db",
        tmp_path,
        "--diamond-db",
        tmp_path / "reference.dmnd",
        "--tool-inventory",
        inventory,
        "--output",
        tmp_path / "sample",
        "--fastp",
        "--cleanup-bam",
    )


def fake_stages(monkeypatch, fail_after=None):
    calls = []

    def simulate(name, outputs):
        def step(_workflow, directory, *args):
            calls.append(name)
            for output in outputs:
                (directory / output).write_bytes(output.encode())
            if name == fail_after:
                raise RuntimeError("simulated interruption")

        return step

    outputs = {
        "filter_reads": ["R1.fq.gz", "R2.fq.gz", "fastp.json", "fastp.html"],
        "assemble": ["contigs.fa"],
        "recruit": [wf.BAM, wf.BAM + ".bai", wf.ANCHORS, "counts.tsv"],
        "genes": ["genes.faa", "genes.gff"],
        "classify": ["classifications.out", "report.tsv"],
        "align_proteins": ["hits.tsv", "taxid_projection.json"],
        "infer": [
            "fit.json",
            "spectrum.tsv",
            "nomination.tsv",
            "contig_anchors.tsv",
            "gene_annotations.tsv",
        ],
    }
    for method, files in outputs.items():
        monkeypatch.setattr(wf.Workflow, method, simulate(method, files))
    return calls


def test_resume_after_failure_and_after_cleanup(tmp_path, sample, monkeypatch):
    original_mate = digest(sample.r1)
    calls = fake_stages(monkeypatch, fail_after="infer")
    with pytest.raises(RuntimeError, match="interruption"):
        wf.run_sample(sample)
    assert "infer" in calls and not (sample.output / ".pending").exists()
    bam = sample.output / "recruitment" / wf.BAM
    expected = digest(bam)
    assert not (sample.output / "cleanup.json").exists()
    sample.resume = True
    calls = fake_stages(monkeypatch)
    wf.run_sample(sample)
    assert calls == ["infer"]
    receipt = json.loads((sample.output / "cleanup.json").read_text())
    assert receipt["sha256"][wf.BAM] == expected
    assert receipt["retained_sha256"][wf.ANCHORS] == digest(
        sample.output / "recruitment" / wf.ANCHORS
    )
    assert receipt["profile_sha256"]["contig_anchors.tsv"] == digest(
        sample.output / "profile/contig_anchors.tsv"
    )
    assert receipt["status"] == "deleted" and not bam.exists()
    assert not (sample.output / "filtered/R1.fq.gz").exists()
    assert digest(sample.r1) == original_mate
    calls.clear()
    wf.run_sample(sample)
    assert calls == []
    assert json.loads((sample.output / "cleanup.json").read_text()) == receipt
    (sample.output / "profile").rename(tmp_path / "previous-profile")
    wf.run_sample(sample)
    assert calls == ["filter_reads", "recruit", "infer"]
    assert not bam.exists()
    (sample.output / "profile/spectrum.tsv").write_bytes(b"changed")
    with pytest.raises(ValueError, match="SHA256"):
        wf.run_sample(sample)
    sample.r1.write_bytes(b"changed")
    with pytest.raises(ValueError, match="changed"):
        wf.run_sample(sample)


def test_existing_unrelated_output_is_preserved(sample):
    sample.output.mkdir()
    marker = sample.output / "keep"
    marker.write_bytes(b"mine")
    for resume in (False, True):
        sample.resume = resume
        with pytest.raises((ValueError, FileExistsError)):
            wf.run_sample(sample)
    assert list(sample.output.iterdir()) == [marker]


@pytest.mark.parametrize("compressed", [False, True])
def test_import_and_resume_without_megahit(tmp_path, sample, monkeypatch, compressed):
    contents = b">c1 label\r\nAGC\r\n>c2\r\nNTTt\r\n"
    src = tmp_path / ("assembly.fa.gz" if compressed else "assembly.fa")
    src.write_bytes(gzip.compress(contents) if compressed else contents)
    original = digest(src)
    sample.contigs = src
    tools = wf.read_json(sample.tool_inventory)
    del tools["megahit"]
    wf.dump(sample.tool_inventory, tools)
    calls = fake_stages(monkeypatch)
    wf.run_sample(sample)
    out = sample.output / "assembly/contigs.fa"
    assert out.read_bytes() == contents and not os.path.samefile(out, src)
    assert digest(src) == original
    assert "assemble" not in calls and {"recruit", "genes", "infer"} <= set(calls)
    manifest = wf.read_json(sample.output / "run.json")
    assert manifest["assembly_source"]["sha256"] == original
    assert "megahit" not in manifest["tools"]
    assert wf.read_json(sample.output / "cleanup.json")["status"] == "deleted"
    sample.resume = True
    calls.clear()
    wf.run_sample(sample)
    assert calls == []
    src.write_bytes(src.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="configuration changed"):
        wf.run_sample(sample)


@pytest.mark.parametrize(
    "body",
    [
        b"ACGT\n",
        b">\nACGT\n",
        b">a\n>b\nACT\n",
        b">a first\nACT\n>a next\nA\n",
        b">a\nAC?\n",
        b">a\n",
    ],
)
def test_invalid_assembly_is_not_published(tmp_path, sample, monkeypatch, body):
    src = tmp_path / "bad.fa"
    src.write_bytes(body)
    sample.contigs = src
    sample.fastp = False
    calls = fake_stages(monkeypatch)
    with pytest.raises(ValueError, match="contig"):
        wf.run_sample(sample)
    assert not calls and src.read_bytes() == body
    assert not (sample.output / "assembly").exists()
    assert not (sample.output / ".pending").exists()


def test_workflow_tool_arguments(tmp_path, sample, monkeypatch):
    with wf.workspace(sample) as ctx:
        job = wf.Workflow(ctx, sample)
        calls = {}
        job.contigs = tmp_path / "contigs.fa"

        def command(name, pipeline, work, output=None):
            calls[name] = [[str(v) for v in argv] for argv in pipeline]
            if name == "megahit":
                (work / "build").mkdir()
                (work / "build/final.contigs.fa").write_text(">x\nACT\n")
            if name == "bam_index":
                raise RuntimeError("pipeline captured")
            if name == "diamond":
                (work / "raw.tsv").touch()

        monkeypatch.setattr(ctx, "command", command)
        job.assemble(tmp_path)
        assert ["--memory", "0.45"] == calls["megahit"][0][-4:-2]
        with pytest.raises(RuntimeError, match="captured"):
            job.recruit(tmp_path)
        mapper, view, sorter = calls["recruitment"]
        assert mapper[mapper.index("-t") + 1] == "12"
        assert view[view.index("-F") + 1] == "2308"
        assert sorter[sorter.index("-@") + 1] == "3"
        assert sorter[sorter.index("-m") + 1] == "768M"
        job.classify(tmp_path, False)
        job.fq = [tmp_path / "1.fq.gz", tmp_path / "2.fq.gz"]
        job.classify(tmp_path, True)
        for name in ("kraken_contigs", "kraken_pairs"):
            argv = calls[name][0]
            assert argv[argv.index("--confidence") + 1] == "0"
            assert argv[argv.index("--minimum-hit-groups") + 1] == "2"
            assert ("--gzip-compressed" in argv) == (name == "kraken_pairs")
        (job.root / "genes").mkdir()
        (job.root / "genes/genes.faa").write_text(">g\nM\n")
        job.align_proteins(tmp_path)
        argv = calls["diamond"][0]
        assert argv[argv.index("--outfmt") + 1 :] == [
            "6",
            "qseqid",
            "sseqid",
            "stitle",
            "pident",
            "length",
            "bitscore",
            "evalue",
        ]


def test_server_python_prefix_or_base(tmp_path, monkeypatch):
    from metabridge_core import workflow_tools as wt

    source, destination = tmp_path / "history", tmp_path / "new"
    core = source / "env/core_py311"
    monkeypatch.setattr(wt, "server_mode", lambda: True)
    monkeypatch.setattr(wt, "SERVER_INPUT", source)
    monkeypatch.setattr(wt, "SERVER_OUTPUT", destination)
    for prefix, base in ((core, tmp_path), (tmp_path, core)):
        monkeypatch.setattr(sys, "prefix", str(prefix))
        monkeypatch.setattr(sys, "base_prefix", str(base))
        wt.validate_destination(destination / "sample", 16)
    monkeypatch.setattr(sys, "base_prefix", str(tmp_path))
    with pytest.raises(ValueError, match="requires"):
        wt.validate_destination(destination / "sample", 16)


@pytest.mark.skipif(not hasattr(os, "sched_getaffinity"), reason="Linux CPU affinity")
def test_pipeline_cpu_allocation_is_restored():
    from metabridge_core.workflow_tools import cpu_budget

    before = os.sched_getaffinity(0)
    with cpu_budget(1) as selected:
        assert len(selected) == 1 and set(selected) == os.sched_getaffinity(0)
    assert os.sched_getaffinity(0) == before


def test_build_db_calls_diamond_and_hashes_database(tmp_path, monkeypatch):
    protein = tmp_path / "labelled.faa"
    protein.write_text(">p1 taxid:11\nMGTA\n")
    inv = tmp_path / "db.json"
    inv.write_text(json.dumps({"diamond": sys.executable}))
    out = tmp_path / "database"
    args = parse(
        "build-db", "--proteins", protein, "--tool-inventory", inv, "--output", out
    )

    def capture(self, name, command, work):
        argv = command[0]
        assert argv[:2] == [sys.executable, "makedb"]
        assert (work / "tagged.faa").read_text().startswith(">p1|taxid:11")
        Path(argv[argv.index("--db") + 1]).write_bytes(b"test database")

    monkeypatch.setattr(Executor, "command", capture)
    wf.build_db(args)
    assert json.loads((out / "database.json").read_text())["database_sha256"] == digest(
        out / "reference.dmnd"
    )
    assert (out / "reference_species.tsv").read_text() == "species_taxid\n11\n"
    assert not (out / ".pending").exists()


def test_space_drop_at_sample_end_preserves_counts_and_anchors(tmp_path, monkeypatch):
    from metabridge_core import workflow_tools

    base = tmp_path / "server-v38"
    root = base / "sample"
    args = argparse.Namespace(output=root, resume=False, threads=16, r1=Path("r1"))
    monkeypatch.setattr(wf, "server_mode", lambda: True)
    monkeypatch.setattr(wf, "validate_destination", lambda *args: None)
    monkeypatch.setattr(wf, "SERVER_OUTPUT", base)
    amounts = iter([81, 81, 79, 79, 81])

    def probe():
        return {
            "utc": "test",
            "stdout": "mock df output",
            "free_bytes": next(amounts) * 1024**3,
        }

    monkeypatch.setattr(wf, "server_space", probe)
    monkeypatch.setattr(workflow_tools, "server_space", probe)
    with pytest.raises(SpacePause):
        with wf.workspace(args):
            rec = root / "recruitment"
            rec.mkdir()
            for name in (wf.BAM, wf.BAM + ".bai", wf.ANCHORS, "counts.tsv"):
                (rec / name).write_text(name)
            info = {f.name: digest(f) for f in rec.iterdir()}
            wf.dump(rec / ".stage.json", {"outputs": info, "name": "recruitment"})
    assert not list(root.rglob("*.bam"))
    assert digest(root / "paused/recruitment" / wf.ANCHORS) == info[wf.ANCHORS]
    assert digest(root / "paused/recruitment/counts.tsv") == info["counts.tsv"]
    assert (
        wf.read_json(root / "pause_cleanup.json")["files"]["recruitment"][wf.BAM]
        == info[wf.BAM]
    )
    assert not (base / ".active_sample.json").exists()
