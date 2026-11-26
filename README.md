# MetaBridge

MetaBridge estimates the composition of a metagenomic sample from nucleotide
classifications, contig recruitment and protein alignments. It fits a weighted
mixture over reference species, unresolved genus or family states, and an
unresolved remainder. The weights describe the modeled read-pair equivalents.
An unresolved state alone does not establish the identity of a new species.

## Installation

From a clone of this repository, install the Linux environment and the library:

```sh
conda env create -f environment.yml
conda activate metabridge
python -m pip install --no-deps .
```

For a Python environment with the upstream tools installed separately:

```sh
python -m pip install '.[plot,test]'
```

## Profile a sample

The community command starts with prepared evidence. Supply a reference-species
registry, an NCBI taxonomy dump, Kraken 2 classifications, a recruitment BAM and
its index statistics, Prodigal protein coordinates, and DIAMOND protein hits.
Edit the paths in `configs/community.json` to point to the same sample and
reference collection. Relative paths in the configuration resolve against the
configuration file's directory.

```sh
python scripts/profile_community.py --config configs/community.json --output results/sample
python scripts/plot_profile.py --input results/sample/spectrum.tsv --output results/composition.svg
```

`spectrum.tsv` reports the state type, taxonomic identifier and mixture weight.
`nomination.tsv` records genus support and admission. `fit.json` records the
modeled denominator, active genera and EM convergence. The output directory
must be new. The [input specifications](scripts/README.md) give the expected
column order, identifier conventions and reference requirements.

## Controlled mixture benchmark

The 30-genome experiment has a design-specified registry with 25 reference
species and five genus proxies. The benchmark command reads that registry;
the community command nominates genera from sample evidence.

```sh
python scripts/benchmark.py --root prepared_benchmark --output results/controlled
python scripts/evaluate.py --input results/controlled/scorecard.tsv --output results/metrics.tsv
python tests/check_benchmark.py --scorecard results/controlled/scorecard.tsv
```

The [public dataset index](manifests/public_benchmarks.tsv) lists the CAMI II
Marine and Plant challenges and the ENA accessions for the Even and Log mock
communities. These downloads have their own input layouts. The 30-genome
commands above require the prepared design and its evidence files.

## Verification and citation

Run the unit tests from the repository root. The checksum manifest preserves
the bytes of the 16 inference modules used for the manuscript.

```sh
python -m pytest
sha256sum -c manifests/core.sha256
```

The profiling commands use rank-specific ancestor lookups. In the frozen
library, `Taxonomy.lca()` can return the root for sibling taxa that share a
closer ancestor. An expected-failure test records this case. The profiling and
benchmark commands do not call this helper.

Use [CITATION.cff](CITATION.cff) for the authors, software version and project
title. The package is distributed under the [MIT License](LICENSE).
