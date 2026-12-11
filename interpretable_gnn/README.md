# Interpretable pairwise GNN — Kota's CS 224W implementation

This directory reproduces the missingness analysis, the single pairwise GNN, and Tables 1 and 2 of the project. It uses the six chromosome 6 CSVs already in [the shared data directory](../data/). The [accession manifest](../metadata/ctcf_manifest.tsv) identifies the files: run 1 in this analysis is rep2 in that manifest, run 2 is rep1, and run 3 is rep3.

## Reproduce the analysis

From the repository root, with Python 3.13 on CPU:

```sh
cd interpretable_gnn
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python run.py missingness
python run.py train
python run.py table1
python run.py table2
```

Each analysis prints JSON. Training uses seed 11 and writes one local checkpoint to `output/seed11.pt`; the two table commands reuse it. To use an existing copy of the trained weights, pass `--checkpoint PATH` to either table command.

| Report section | What runs |
| --- | --- |
| Preliminary data analysis | [Matching and graph construction](chromatin/dataset.py): match across conditions within each run and partition, retain at least 37 shared segments, and form separate graphs from their own coordinates. [Missingness control](chromatin/report_results.py): fit detection-frequency classifiers before and after cropping and evaluate on the same 50-graph validation bags. |
| Model architecture | [Pairwise updates and graph readout](chromatin/incident.py), [learned parameters](chromatin/parameters.py), and [bag-level training](chromatin/training.py). The unordered pair-ID embedding is added on observed edges only. |
| Table 1 | [Test scoring and uncertainty](chromatin/report_results.py): average logits within 10- and 50-graph bags, use a cutoff chosen on reserved training bags, and bootstrap 20,000 times by resampling matched bag pairs within run. |
| Table 2 and segment 37 | [Per-pair contributions](chromatin/attribution.py) and [contact rankings](chromatin/report_results.py): choose five contacts on training and validation, then report test ranks and class-specific contact counts among graphs where both segments were visible. Readout numbers equal internal indices plus four. |

The bootstraps describe the represented experimental runs. The two rates reported for 25–37 and 24–37 are separate pairwise frequencies; they do not by themselves measure how often the three segments were together.

Source measurements: [Hafner et al., Molecular Cell (2023)](https://doi.org/10.1016/j.molcel.2023.04.008). The [license](LICENSE) in this directory covers the software.
