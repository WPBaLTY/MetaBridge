# Profiling and scoring

Run the commands from the repository root after installing the Python package.
The two inference commands use different sources for their state registries.

## Community profiles

```sh
python scripts/profile_community.py --config configs/community.json --output results/community
python scripts/plot_profile.py --input results/community/spectrum.tsv --output results/composition.svg
```

Copy the input map in `configs/community.json` and supply files from one sample
and one taxonomy build. Relative names resolve from the directory containing
the input map. The model parameters used for community inference are in
`configs/community_parameters.json`. The plotting command requires Matplotlib
and accepts SVG, PDF or 600 dpi PNG output.

| Input key | Expected format |
| --- | --- |
| `taxonomy` | NCBI taxonomy directory with `nodes.dmp` and `names.dmp`. |
| `reference_species` | Tab-separated table with one distinct `species_taxid` per row. Define the registry from the reference databases before using sample observations. For the shared-reference analysis, include the species represented in both the nucleotide index and the protein database. |
| `kraken_contigs` | Standard five-column Kraken 2 output for the complete assembly, including unclassified contigs and k-mer runs. |
| `kraken_reads` | Standard Kraken 2 paired output, one row per input read pair, with a unique pair identifier and two lengths separated by a vertical bar. |
| `contig_counts` | Four-column SAMtools idxstats output corresponding to the recruitment BAM. |
| `bam` | BAM of mapped primary segments aligned to the same assembly. Read names must match the pair identifiers in the Kraken output after applying the selected `--qname-mode`. |
| `prodigal_faa` | Prodigal protein FASTA with coordinates in the headers. Removing the final underscore and gene number from a query ID must yield its assembly contig ID. |
| `diamond` | Headerless DIAMOND blastp rows in the order `qseqid sseqid pident length bitscore evalue`. Project reference accessions to species with the same taxonomy, retain hits to registry species and include `taxid:<species_taxid>` in each subject ID. Preserve row order for tied scores. |

This prepared-evidence command reads the upstream outputs from a single sample.
For paired FASTQ, the installed `metabridge run` command generates these inputs.
A candidate genus needs at least two
registry species and support from at least three contigs. Each supporting contig
has a known-species k-mer fraction below 0.50, at least two protein-supported
genes, a best identity in [65, 96.5) percent and at least 0.60 of its protein
genus support assigned to the candidate. The frozen core applies its state
activation rules during the fit. This configuration uses no read-level protein
evidence. The controlled benchmark below also incorporates translated reads.

`nomination.tsv` lists every eligible genus, its supporting contig count and
the admission decision. `spectrum.tsv` gives each model state's share of the
full fitted mixture, including dark mass. `fit.json` gives convergence,
iteration count, active genus taxids and total observation weight. The
community fit uses read-pair equivalents as its weight unit. These weights do
not establish the species identity of an unresolved observation.

## Controlled benchmark

```sh
python scripts/benchmark.py --root prepared/benchmark_30 --output results/benchmark
python scripts/evaluate.py --input results/benchmark/scorecard.tsv --output results/metrics.tsv
```

The controlled entry point uses the design-specified withheld taxa. It accepts
the prepared 30-genome benchmark layout:

```text
genome_manifest.tsv
01_ref_db/kraken_db/taxonomy/{nodes.dmp,names.dmp}
03_work/kraken2_contigs.out
03_work/diamond_contigs.tsv
03_work/contigs_genes.faa
03_work/contig_read_counts.tsv
03_work/kraken2.out
03_work/contig_mapped.bam
03_work/orphans_blastx.tsv
03_work/reads_blastx.tsv
```

The tab-separated genome manifest has no header. Its columns are accession,
species taxid, genus taxid, family taxid, name, design role and true abundance
fraction. Follow the benchmark's existing manifest order. The seven columns
supply the controlled state design and scorecard. Use the community command
for samples without a controlled design.

`scorecard.tsv` lists design targets. Evaluation requires distinct target
nodes and abundance fractions on a common denominator. It retains the supplied
fractions, reports their sums and scores only the target rows. The full fitted
mixture including dark mass is in `spectrum.tsv`. The Aitchison calculation
adds a pseudocount of 1e-6 to each target and applies the centred log-ratio
transform. The F1 detection threshold is a fraction of 0.01. The public dataset
index identifies CAMI II and the sequenced mock communities; each requires its
own preparation and reference design.
