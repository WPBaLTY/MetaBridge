# MetaBridge

MetaBridge estimates the composition of a metagenomic sample from nucleotide
classifications, contig recruitment and protein alignments. It fits a weighted
mixture over reference species, unresolved genus or family states, and an
unresolved remainder. The weights describe the modeled read-pair equivalents.
An unresolved state alone does not establish the identity of a new species.

## Installation

Version 1.2.0 can rescue a species from a diluted nucleotide signal when its registered genus has
several species and both nucleotide and gene evidence identify the same species. The route is
recorded as `concordant_clade_species_rescue`. With no full translated-read evidence, active
genera can be rebalanced from recruited contig and fragment-matched orphan protein evidence.
The direct species fraction must be at least 0.10. Support on the candidate and its
own ancestors up to the genus must recover the ordinary 0.50 nucleotide threshold.
The earlier 0.35 clade threshold is available through `concordant_rescue_min_clade_frac`.
The update preserves each genus total. In the contig-and-orphan update, the proposed
mass for each named species is capped at its abundance from the independently fitted
mixture before redistribution. Excess protein-proposed mass returns to the unresolved
node of the same genus. This avoids counting protein concordance twice when a missing
species has a very similar sister. Full translated-read priors retain their separate
evidence model. Within each active genus, the fraction of reconciled orphan votes among
all contig and orphan votes determines the strength of the update. No orphan votes
leave the original EM split intact. The profile records both vote totals.

For paired FASTQs, `metabridge run --orphan-blastx` searches the two segments of fragments
with neither mate recruited. Prepared profiles can provide `orphans_blastx`, `reads_blastx`
and an optional `orphan_id_map` in their evidence JSON. The map has the tab-separated header
`anonymous_id` and `physical_fragment_id`; each anonymous query must identify a single
physical fragment. Both mates compete by alignment bitscore. A nonempty evidence stream
with zero usable matches emits a warning. After recruitment cleanup, provide
`mapped_segments` (the retained gzipped primary-segment ledger) in place of `bam`.
The profile command checks its per-contig counts against idxstats before inference.

With Python 3.11–3.13 on Linux, install the package from its source directory.
The plot extra installs Matplotlib.

```sh
python -m pip install '.[plot]'
metabridge --version
metabridge --help
```

For a fresh environment that also includes the upstream tools, use
`conda env create -f environment.yml`, activate `metabridge` and run
`python -m pip install --no-deps .`. An existing site environment can supply
its own binaries. The TSV tool inventory uses the columns `tool` and
`absolute_path`. A JSON mapping of tool names to absolute paths is also
accepted. Pass the same inventory to database construction and read processing.

## From paired reads to a profile

Pass `--contigs existing/final.contigs.fa` to `metabridge run` to reuse an
assembly. The workflow verifies FASTA identifiers and preserves them for
recruitment, annotation and comparison with existing bins. DIAMOND databases
with `prok_<species_taxid>_<ordinal>` identifiers supply their species taxids
directly. Other accession-based databases can use a TSV or gzipped TSV with
`--taxid-map`.

Start with paired FASTQ, a prepared Kraken 2 database, an NCBI taxonomy dump
and reference proteins labeled with the corresponding species taxids. The
example assumes the reference proteins and the Kraken 2 database cover the
same species. Replace the paths with those for your reference build.

```sh
metabridge build-db --proteins reference/proteins.faa \
  --output db/protein --threads 16 --tool-inventory tools.tsv

metabridge run --r1 reads/sample.R1.fastq.gz --r2 reads/sample.R2.fastq.gz \
  --kraken-db reference/kraken2 --diamond-db db/protein/reference.dmnd \
  --taxonomy reference/taxonomy --reference-species db/protein/reference_species.tsv \
  --tool-inventory tools.tsv --threads 16 --cleanup-bam --output results/sample

metabridge plot --input results/sample/profile/spectrum.tsv \
  --output results/sample/composition.svg
```

Protein IDs can include `taxid:N` or be mapped with `--taxid-map` (TSV columns
`protein_id` and `species_taxid`). For an existing DIAMOND database, supply
its species registry and subject-ID mapping to `run` as needed. Use `--resume`
with the same inputs and output directory to resume an interrupted sample.

## Profile prepared evidence

The community command starts with prepared evidence. Supply a reference-species
registry, an NCBI taxonomy dump, Kraken 2 classifications, a recruitment BAM and
its index statistics, Prodigal protein coordinates, and DIAMOND protein hits.
Edit the paths in `configs/community.json` to point to the same sample and
reference collection. Relative paths in the configuration resolve against the
configuration file's directory.

```sh
metabridge profile --config configs/community.json --output results/prepared
metabridge plot --input results/prepared/spectrum.tsv --output results/prepared.svg
```

`spectrum.tsv` reports the state type, taxonomic identifier and mixture weight.
`nomination.tsv` records genus support and admission. The output directory
must be new. See the [input specifications](scripts/README.md).

| Output | Interpretation |
| --- | --- |
| `contig_anchors.tsv` | One row per assembly contig. `weight` is half the number of recruited primary segments. `route_layer` and `route_reason` describe the evidence used. `state`, `taxid` and `posterior` describe the fitted assignment. A contig with zero recruitment can still receive an assignment. A contig with no usable Kraken k-mer runs is `UNMODELED` and has an empty posterior. |
| `gene_annotations.tsv` | One row per predicted gene. `host_taxon` and `host_confidence` describe the contig assignment. `gene_origin` and `gene_confidence` describe the protein-based assignment after weighting by sample abundance. `hgt_flag` marks a confident cross-lineage disagreement for follow-up. A gene with `status=no_protein_evidence` retains the available host assignment and has empty origin and HGT fields. |
| `fit.json` | `modeled_pair_equivalents` gives the modeled observation weight. `em_converged`, `em_iterations` and `active_genus_taxids` describe the fit. In `module4_metrics`, `n_genes` counts scored genes. When this count is positive, `n_hgt_flagged` and `hgt_fraction` summarize the flagged genes among them. |

By default, read-name matching uses the first whitespace-delimited token and
removes a terminal `/1` or `/2`. Use `--qname-mode literal` with `run`, `profile`
or `benchmark` to retain the original identifiers for comparison.
Normalized mode joins optional translated orphan evidence by fragment ID. It
counts each matched fragment once and reports unmatched translated IDs in
`fit.json`. For historical tables that replaced fragment names with anonymous
segment numbers, use literal mode to reproduce v1.0.0's aggregate allocation.

The EM stores a shared likelihood floor and explicit per-observation support.
Contig anchors use the reported mixture, including any enabled rebalancing.
Programmatic access to `EMResult.gamma` explicitly materializes the full
posterior matrix. The normal profiling commands decode hosts with sparse rows.

## Controlled mixture benchmark

The 30-genome experiment has a design-specified registry with 25 reference
species and five genus proxies. The benchmark command reads that registry;
the community command nominates genera from sample evidence.

```sh
metabridge benchmark --root prepared_benchmark --output results/controlled
python scripts/evaluate.py --input results/controlled/scorecard.tsv --output results/metrics.tsv
python tests/check_benchmark.py --scorecard results/controlled/scorecard.tsv
```

The [public dataset index](manifests/public_benchmarks.tsv) lists the CAMI II
Marine and Plant challenges and the ENA accessions for the Even and Log mock
communities. These downloads have their own input layouts. The 30-genome
commands above require the prepared design and its evidence files.

## Verification and citation

Run the unit tests from the repository root and verify the source files
against the checksum manifest for this version.

```sh
python -m pip install '.[test]'
python -m pytest
sha256sum -c manifests/core.sha256
```

Use [CITATION.cff](CITATION.cff) for the authors, software version and project
title. The package is distributed under the [MIT License](LICENSE).
