# Chromatin2Disease
Predicting cell states via GNN-based classifier on chromatin-tracing data. This project is initially built as a class project for Stanford CS224W (Fall 2026).

## Background

Chromatin, DNA wrapped around histone proteins, folds into loops and domains that help decide which genes are
switched on. Chromatin tracing, for example [ORCA](https://doi.org/10.1038/s41586-019-1035-4), images this folding
in single cells. It records the 3D position of each of a run of consecutive genomic segments, so every traced
chromosome is a chain of 3D points that maps naturally onto a graph. The data come from the
[4D Nucleome Data Portal](https://doi.org/10.1038/s41467-022-29697-4) in the FOF-CT format, whose core table has one
imaged spot per row: its trace, its xyz and its genomic interval.

- **CTCF** marks chromatin-domain boundaries and stops cohesin from extruding loops further. Hafner et al. (2023,
  *Mol Cell*, [doi](https://doi.org/10.1016/j.molcel.2023.04.008)) degraded CTCF with an auxin-inducible degron in
  mouse embryonic stem cells and traced the *Hoxa* domain on chr6 in untreated and auxin-treated cells.

**The task:** auxin (label 1) against untreated (label 0) on the *Hoxa* domain, 73 segments of 30 kb
(50.59–52.75 Mb).

## Setup and data

```bash
conda env create -f environment.yml && conda activate chromatin2disease
```

All six chr6 CSVs are included in `data/`, so you can run the pipeline without downloading data or installing the AWS CLI.
**Optional:** Run `bash scripts/download_data.sh` to verify the files against `metadata/ctcf_manifest.tsv`.
The script requires the AWS CLI only when it needs to download a missing file or replace one that fails its checksum.
Downloads use the public 4DN S3 bucket and do not require an AWS account.

| replicate | untreated (experiment / file) | auxin (experiment / file) |
|---|---|---|
| rep1 | 4DNEX69R54RT / 4DNFIKVZTN9K | 4DNEXZFUSZYX / 4DNFIIOVHG1I |
| rep2 | 4DNEXTZDK167 / 4DNFIZWUQTXF | 4DNEXGPCGGM9 / 4DNFIJYFR8FT |
| rep3 | 4DNEXMW5AM74 / 4DNFID7HZ8LX | 4DNEXERBJAP8 / 4DNFI4VLY3WU |

The replicate numbers are inferred from shared imaging runs, not taken from 4DN metadata.
The [interpretable-model project](interpretable_gnn/) (our companion project) uses the
same six files (identical SHA-256) and groups them the same way. Their runs 1, 2 and 3 are our rep2, rep1 and rep3.
Coordinates are in nm.


## Pipeline

**Visibility matching (`graphs.py`).** The microscope misses segments, and which ones it misses differs by
condition. Before matching, a logistic regression on only *which* segments were detected scored a test ROC-AUC of
0.595, so any model that knows segment identity could learn from the gaps. Following the interpretable-model project's control:

1. Keep the traces with at least 37 of the 73 segments detected (`--min-loci`). That leaves 11,488 traces, the same
   number as the interpretable-model project.
2. Split before matching. The random split is 70 / 15 / 15%, stratified by condition × replicate. With
   `--test-replicate repN`, that replicate is the test set and 15% of the others is validation.
3. Within each split and replicate, pair untreated with auxin traces by a Hungarian assignment. It maximises the
   number of pairs sharing at least 37 segments, then the total overlap. Cut both traces to their shared
   segments and drop unpaired traces.

Partners have identical node sets, so detected segments carry no label information. The mask-only control below
scores exactly 0.500.

**Graphs.** The nodes are the shared segments. Each node has:
* `x`, its genomic position (0–1);
* `pos`, its centred xyz ÷ the training traces' median radius of gyration (419 nm);
* `bin`, its segment index (0–72).

Edges are contacts only, in both directions: closer than 238 nm (`--contact-nm`) and not grid neighbours.

| split | matched pairs, train / val / test | mean shared segments / contacts, test |
|---|---|---|
| random | 3,191 / 660 / 664 | 42.8 / 134 |
| rep3 held out | 3,359 / 583 / 625 | 38.2 / 102 |

**Models.** Every model is trained on train and early-stopped or tuned on validation trace ROC-AUC. Test is
scored once.

* **Contact logistic regression** (`baseline.py`, `contact`). Each of the 2,628 segment pairs gets a soft contact,
  σ((238 nm − d_ij) / 60 nm). A pair the trace lacks gets the training mean, which is the same for both partners.
  The features are standardised on train, and the L2 logistic regression's C comes from a grid on validation; it
  picks 1e-4 to 2e-4.
  * `distance` is the same model on raw distances (training-median fill).
  * `mask` is the leak control, on which segments are present.
* **GNNs** (`model.py`, `train.py`).

  ```
  h_v^(0) = Linear([x_v ‖ p_v]) + Emb(bin_v)   default;  Linear(p_v) with --xyz-only
          = MLP([x_v ‖ g_v]) + Emb(bin_v)      --geo: rotation-invariant node features g_v instead of xyz
  h_v^(k) = σ( NORM( MSG_self(h_v) + AGG_{u∈N(v)} MSG(h_u) ) )      [+ h_v with --residual]
  h_G     = ELU( Σ_v softmax_v(Linear(h_v)) · MSG(h_v) )
  ŷ       = sigmoid( w·h_G + b  [+ mean_v ⟨w_{bin_v}, h_v⟩ with --seg-readout] )
  ```

  * AGG is a single-head `GATConv` (`--conv gat`) or GraphSAGE's mean aggregator (`--conv sage`).
  * `features.py` computes 52 features per node from the trace's own distances. With missing-value flags that
    makes 75 inputs, z-scored on training nodes. The features are:
    * distances to segments ±1 and ±2;
    * density within 150, 250 and 400 nm;
    * bend angle;
    * local and trace radius of gyration;
    * contacts spanning the node;
    * insulation between the 2–12 segments on either side;
    * degree;
    * random-walk return probabilities.
  * NORM is `BatchNorm1d` (`--norm batch`) or none. σ is ELU.
  * xyz is randomly rotated in training (`--no-rotation` keeps the microscope frame). `--geo` models are invariant,
    so they are not rotated.
* **Pair transformer** (`pairformer.py`, `--arch pair`). Each trace is laid on the 73-segment grid, masked to its
  segments, so every segment pair is an edge.
  * Each pair gets channels c_ij = Σ_k rbf_k(d_ij) W(i, j, k), with W = A + S[|i − j|] + U_i U_jᵀ C: a low-rank
    distance-response curve for every segment pair.
  * Two pre-LN attention layers (4 heads, width 64) use the channels as per-head attention biases.
  * The readout joins gated node pooling with the mean over pairs of 8 more channels.
* **Hierarchical block GNN** (`hiergnn.py`, `--arch hier`; the best single model, config `pnb4_8` of
  `experiments/hierarchy`). There is no message passing between segments. Segments are grouped into fixed windows
  of 4 and of 8 consecutive segments, in two parallel branches.

  ```
  h_i   = MLP(g_i) + Emb(i)                                     g_i: the 75 invariant features
  Z_ij  = (σ((238 − d_ij)/59.5) − μ_ij) / s_ij                  μ, s from training traces
  E_cd  = ELU(sym(MLP([vec Z_block(c,d) ; vec mask_block(c,d)]) + P_cd))   one edge per window pair
  u_c   = Drop(ELU(LN(W_0 u_c^0 + mean_d E_cd ⊙ V u_d^0)))      one window layer; u_c^0 pools h over window c
  ŷ     = sigmoid( w·Drop(ELU([mean_i h_i ; f_4 ; f_8])) + segment, window and block-edge linear readouts )
  ```

  Here f_w is that branch's pooled window and block-edge features. The ablations
  (`experiments/final/ABLATIONS.md`) show that the block-edge readout (−0.031 test AUC without it) and the second
  resolution (−0.012) carry the gain. The window message-passing layer, the geo features and segment identity add
  nothing measurable.
* **node2vec** (`node2vec.py`).
  * Locus graph: built from the training traces' contact frequencies. Each segment keeps its 10 strongest
    partners, 439 edges in all.
  * Embedding: walks and a skip-gram give a 64-dimensional z_s per segment.
  * Classifier: a trace is φ(G) = (1/|V|) Σ_{(i,j)∈E} z_i ⊙ z_j, scored by a logistic regression (C = 0.05).
* **Hybrid residual GNN** (`experiments/hybrid`). logit = fixed contact-LR logit + a 2-layer GraphSAGE on the
  invariant features, whose output layer starts at zero, so training starts from the LR. Training traces get
  out-of-fold LR logits. Five initialisations are averaged.
* **Local-frame GNN** (`experiments/geometry`). Two continuous-filter layers whose edge filter sees the 3D distance,
  the genomic separation and 9 angles between the local chain frames of the two segments (rotation and mirror
  invariant). Three initialisations are averaged.
* **Augmented geo GNN** (`experiments/pretrain`). Two continuous-filter layers on the invariant features. Each epoch,
  every matched training pair is re-cut to the same random subset of its shared segments; test logits average the
  original and 7 such re-cuts.
* **Ensemble** (`ensemble.py`). Each member's logits are z-scored with that member's own validation logits, then
  averaged with equal weights. No labels are used, and nothing is fitted. The final model is a 5-GNN ensemble: the
  hierarchical block GNN, the hybrid residual GNN, the local-frame GNN, the augmented geo GNN and the pair
  transformer. It was chosen among candidate member sets on validation of seeds 0–2
  (`experiments/final/ensemble_search.txt`).

## Usage

Experiment shell scripts use `python` from the active environment. To choose another interpreter, set `PY` to its executable path before running a script.

```bash
python -m chromatin2disease.baseline --out runs/baseline        # distance, contact and mask logistic regressions
python -m chromatin2disease.train --out runs/gat                # 3-layer GAT (defaults)
python -m chromatin2disease.train --conv sage --out runs/sage  # 3-layer GraphSAGE
python -m chromatin2disease.train --geo --conv sage --layers 2 --norm batch --seg-readout \
    --batch-size 32 --epochs 50 --patience 10 --out runs/geo_sage   # GraphSAGE on invariant features
python -m chromatin2disease.train --arch pair --layers 2 --batch-size 32 --epochs 40 --patience 10 --out runs/pair
python -m chromatin2disease.train --arch hier --out runs/hier   # hierarchical block GNN (pnb4_8 defaults)
python -m chromatin2disease.node2vec --out runs/node2vec
python -m chromatin2disease.ensemble experiments/hierarchy/runs/pnb4_8_s0 experiments/hybrid/runs/resid_sage_x5_s0 \
    experiments/geometry/runs/frame2_i3_s0 experiments/pretrain/runs/augdrop3_tta8_s0 runs/pair --out runs/ensemble5
python -m chromatin2disease.compare runs/hier runs/baseline:contact          # paired bootstrap of the test AUC gap
python -m chromatin2disease.interpret runs/gat                  # readout attention per segment (GNN runs)
python -m pytest -q tests
```

Every training command accepts `--seed` (it sets the split and the weights) and `--test-replicate`.

| flag | default | | flag | default |
|---|---|---|---|---|
| `--arch` (`gnn`, `pair`, `hier`) | `gnn` | | `--dropout` | 0.2 |
| `--conv` (`gat`, `sage`) | `gat` | | `--batch-size` | 10 |
| `--layers` | 3 | | `--lr` (AdamW, weight decay 1e-4) | 1e-3 |
| `--hidden` | 64 | | `--epochs` / `--patience` | 60 / 12 |
| `--norm` (`none`, `batch`) | `none` | | `--test-replicate` (`rep1`–`rep3`) | random split |
| `--geo` / `--seg-readout` | off | | `--min-loci` | 37 |
| `--residual`, `--xyz-only`, `--no-rotation` | off | | `--contact-nm` | 238 |
| `--act` (`elu`, `none`), `--no-attn-leaky` | `elu`, on | | `--seed` (split and weights) | 0 |

Flags that a model cannot use are rejected. For example, `--arch pair --geo` and `--xyz-only --geo` both stop with
an error. `--arch hier` always uses the invariant features. Its defaults are those of `pnb4_8`: hidden 32, 1 window
layer, dropout 0.3, batch 64, weight decay 1e-2, patience 10.

Each run folder gets `config.json`, `metrics.json`, and `val_predictions.csv` and `test_predictions.csv` (one row
per trace, with its logit). GNN runs also write `best.pt`. Parsed traces are cached in `cache/chr6_traces.pt`.
`experiments/` keeps the code, runs, logs and a `NOTES.md` for the models trained outside the package (see the end of
this README).

## Results

Values are ROC-AUC per trace, and per bag of 10 or 50 traces. A bag's traces come from one replicate and one
condition, and its score is their mean logit. Each auxin bag has an untreated counterpart made of the matched
partners. Each split seed changes both the split and the initialisation.

**Final results** (test trace ROC-AUC; seeds 3 and 4 and the held-out replicates were run once, after selection was
frozen)

| model | seeds 0 / 1 / 2 | fresh 3 / 4 | mean 0–4 | bags of 10, mean | rep1 / rep2 / rep3 held out |
|---|---|---|---|---|---|
| **5-GNN ensemble** (final) | 0.719 / 0.718 / 0.714 | 0.741 / 0.716 | **0.722** | **0.956** | — / — / 0.597 |
| hierarchical block GNN (`pnb4_8`) | 0.705 / 0.714 / 0.716 | 0.721 / 0.708 | 0.713 | 0.950 | **0.665** / **0.638** / 0.587 |
| hybrid residual GNN (`experiments/hybrid`) | 0.708 / 0.707 / 0.707 | 0.718 / 0.703 | 0.708 | | — / — / 0.595 |
| augmented geo GNN (`experiments/pretrain`) | 0.702 / 0.700 / 0.687 | 0.731 / 0.686 | 0.701 | | — / — / 0.583 |
| local-frame GNN (`experiments/geometry`) | 0.698 / 0.683 / 0.684 | 0.736 / 0.698 | 0.700 | | — / — / 0.585 |
| contact LR | 0.701 / 0.692 / 0.693 | 0.707 / 0.700 | 0.699 | 0.938 | 0.659 / 0.633 / **0.598** |
| pair transformer | 0.666 / 0.667 / 0.670 | 0.676 / 0.663 | 0.669 | | — / — / 0.573 |
| Interpretable pairwise GNN, faithful re-run (`experiments/interpretable`) | 0.681 / 0.662 / 0.658 | 0.695 / 0.684 | 0.676 | 0.919 | 0.629 / 0.627 / 0.590 |

Paired bootstrap against the interpretable model on the same splits, with 95% intervals:
* 5-GNN ensemble − interpretable model, single trace:
  * seeds 0–4: +0.038, +0.056, +0.056, +0.046 and +0.032, every interval excluding 0;
  * rep3: +0.007 (−0.016, +0.028).
* Hierarchical block GNN − interpretable model on the other held-out replicates:
  * rep1: +0.036 (+0.025, +0.048);
  * rep2: +0.011 (−0.006, +0.028).
* Bags of 10 on the held-out replicates:
  * rep1 and rep2: 0.907 and 0.888 against 0.854 and 0.821;
  * rep3: a tie, 0.753 against 0.755.

Dropping any one member of the 5-GNN ensemble costs 0.001–0.004 (`experiments/final/ABLATIONS.md`). On rep3 no
model gets above 0.60, the contact LR included. Its split-half reliability of the auxin effect is 0.23, against 0.85
for rep1 (`experiments/transfer/NOTES.md`).

**Random split, seeds 0, 1 and 2**

| model (`runs/…`, plus `_s1`, `_s2`) | val, mean | test: seed 0 / 1 / 2 | test, mean | bags of 10 / 50, test mean |
|---|---|---|---|---|
| 5-GNN ensemble (`experiments/final`) | 0.728 | 0.719 / 0.718 / 0.714 | **0.717** | 0.950 / 1.000 |
| hierarchical block GNN (`hier`) | 0.709 | 0.705 / 0.714 / 0.716 | 0.711 | 0.949 / 1.000 |
| contact logistic regression (`baseline:contact`) | 0.701 | 0.701 / 0.692 / 0.693 | 0.696 | 0.939 / 0.997 |
| invariant features + GraphSAGE (`geo_sage`) | 0.690 | 0.678 / 0.674 / 0.688 | 0.680 | 0.921 / 0.997 |
| pair transformer (`pair`) | 0.676 | 0.666 / 0.667 / 0.670 | 0.668 | 0.902 / 0.986 |
| node2vec + logistic regression (`node2vec`) | 0.634 | 0.631 / 0.645 / 0.605 | 0.627 | 0.856 / 0.981 |
| distance logistic regression, C on val (`baseline:distance`) | 0.623 | 0.631 / 0.627 / 0.610 | 0.622 | 0.834 / 0.967 |
| 3-layer GAT on xyz (`gat`) | 0.615 | 0.620 / 0.606 / 0.606 | 0.611 | 0.810 / 0.971 |
| 3-layer GAT, no random rotation (`gat_norot`) | 0.607 | 0.598 / 0.615 / 0.571 | 0.595 | 0.761 / 0.936 |
| distance logistic regression, C = 0.05 (`baseline_c005`, earlier baseline) | 0.580 | 0.587 / 0.603 / 0.557 | 0.582 | 0.734 / 0.946 |
| mask-only logistic regression, leak control | 0.500 | 0.500 / 0.500 / 0.500 | 0.500 | 0.500 / 0.500 |

The table below gives paired bootstrap differences in test trace ROC-AUC (`compare.py`, 2,000 resamples of matched
test pairs), with 95% intervals. Seeds 3 and 4 are the fresh splits.

| comparison | seed 0 | seed 1 | seed 2 | seed 3 | seed 4 |
|---|---|---|---|---|---|
| 5-GNN ensemble − contact LR | +0.018 (+0.001, +0.034) | +0.025 (+0.010, +0.039) | +0.021 (+0.006, +0.036) | +0.034 (+0.021, +0.049) | +0.015 (−0.002, +0.033) |
| hierarchical GNN − contact LR | +0.004 (−0.016, +0.024) | +0.021 (+0.003, +0.039) | +0.023 (+0.006, +0.040) | +0.014 (−0.002, +0.031) | +0.008 (−0.011, +0.029) |
| 5-GNN ensemble − hierarchical GNN | +0.014 (+0.001, +0.027) | +0.004 (−0.009, +0.016) | −0.002 (−0.015, +0.011) | +0.020 (+0.008, +0.030) | +0.007 (−0.006, +0.021) |
| contact LR − node2vec | +0.071 (+0.046, +0.095) | +0.048 (+0.024, +0.071) | +0.088 (+0.065, +0.112) | +0.051 (+0.032, +0.071) | +0.056 (+0.032, +0.078) |
| contact LR − distance LR | +0.071 (+0.045, +0.096) | +0.066 (+0.041, +0.091) | +0.083 (+0.060, +0.106) | | |
| `geo_sage` − GAT | +0.058 (+0.029, +0.087) | +0.068 (+0.036, +0.101) | +0.082 (+0.049, +0.113) | | |
| pair transformer − GAT | +0.047 (+0.014, +0.076) | +0.062 (+0.027, +0.097) | +0.064 (+0.031, +0.097) | +0.089 (+0.055, +0.122) | +0.040 (+0.004, +0.075) |

**Fresh split seeds 3 and 4** (`runs/<model>_s3`, `_s4`). The model search never saw these splits: every
architecture and setting was frozen before they were run, so these numbers carry no selection bias.

| model | test: seed 3 / 4 |
|---|---|
| 5-GNN ensemble | **0.741 / 0.716** |
| hierarchical block GNN | 0.721 / 0.708 |
| contact LR | 0.707 / 0.700 |
| pair transformer | 0.676 / 0.663 |
| node2vec | 0.656 / 0.645 |
| 3-layer GAT | 0.587 / 0.624 |

The ranking from seeds 0–2 holds, and the 5-GNN ensemble is best on both fresh splits.

**rep3 held out** (train and val come from rep1 and rep2; `runs/<model>_rep3`)

| model | trace: train / val / test | bags of 10 (correct / 124) | bags of 50 (correct / 24) | Δ vs GAT, 95% interval |
|---|---|---|---|---|
| 5-GNN ensemble | — / 0.744 / 0.597 | 0.753 (77) | 0.979 (14) | +0.062 (+0.032, +0.091) |
| hierarchical block GNN | 0.788 / 0.726 / 0.587 | 0.716 (73) | 0.944 (14) | +0.053 (+0.021, +0.085) |
| contact LR | 0.827 / 0.717 / **0.598** | 0.771 (82) | 0.924 (18) | +0.064 (+0.032, +0.095) |
| pair transformer | 0.771 / 0.705 / 0.573 | 0.720 (78) | 0.903 (17) | +0.039 (+0.006, +0.070) |
| distance LR, C on val | 0.773 / 0.648 / 0.560 | 0.621 (69) | 0.771 (18) | |
| node2vec | 0.643 / 0.650 / 0.543 | 0.639 (72) | 0.764 (15) | |
| 3-layer GAT | 0.730 / 0.646 / 0.535 | 0.614 (64) | 0.833 (12) | — |
| mask-only control | 0.500 / 0.500 / 0.500 | 0.500 (62) | 0.500 (12) | |
| *Interpretable model (original split), run 3 held out (= our rep3)* | — | — | *0.900 (10 / 20)* | |

**GAT variants, seed 0**

| run (`runs/…`) | model | trace: train / val / test | bags of 10 (correct / 128) | bags of 50 (correct / 22) |
|---|---|---|---|---|
| `gat1` | GAT, 1 layer | 0.685 / 0.640 / 0.614 | 0.804 (74) | 0.950 (11) |
| `gat` | GAT, 3 layers | 0.683 / 0.640 / 0.620 | 0.835 (93) | 0.967 (19) |
| `gat6` | GAT, 6 layers | 0.563 / 0.540 / 0.542 | 0.645 (71) | 0.719 (12) |
| `gat6_res` | + residual | 0.563 / 0.523 / 0.525 | 0.602 (72) | 0.661 (13) |
| `gat6_bn` | + BatchNorm | 0.686 / 0.650 / 0.626 | 0.852 (96) | 1.000 (21) |
| `gat6_bn_res` | + BatchNorm + residual | 0.743 / 0.642 / 0.608 | 0.804 (92) | 0.967 (19) |
| `gat_xyz` | 3 layers, rotated xyz only | 0.544 / 0.548 / 0.532 | 0.597 (64) | 0.736 (11) |
| `sage` | GraphSAGE, 3 layers | 0.756 / 0.658 / 0.607 | 0.795 (84) | 0.983 (17) |
| — | *Interpretable pairwise GNN (original split, 3-seed ensemble)* | — | *0.868 (98)* | *0.992 (20)* |

**Findings**

* **Regularisation and the contact transform mattered most.**
  * The earlier distance baseline (C = 0.05) overfit, with train 0.92 against test 0.58.
  * Picking C on validation lifts it to 0.62.
  * Replacing distances with soft contacts lifts it to 0.70, ahead of node2vec on every seed.
  * The chosen C (1e-4 to 2e-4) is about 300 times smaller than before.
* **Invariant node features fixed the GNN.** Replacing xyz with the 75 invariant features gains 0.06–0.08 over the
  GAT on every seed (`geo_sage`).
* **The best single GNN summarises the contact map in blocks.** The hierarchical block GNN beats the contact LR,
  0.713 against 0.699 mean over seeds 0–4, by embedding contact-map blocks at two resolutions. Its ablations show
  that message passing between windows adds nothing measurable; the block-edge readout carries the gain.
* **The pair transformer beats the GAT by 0.04–0.09 on every seed**, mostly through its per-pair distance kernels.
* **The 5-GNN ensemble is the best model: 0.722 test over seeds 0–4, with bags of 50 ranked perfectly on all
  seeds.** It beats the contact LR on every seed (+0.015 to +0.034; the interval excludes 0 on 4 of 5).
* **A held-out replicate is still the weak point.** On rep3 every model drops to 0.54–0.60.
  * The contact LR transfers best (+0.06 over the GAT), and the ensemble adds nothing.
  * For the four strongest models, bags of 50 still rank at 0.90–0.98, but logit 0 calls only 14–18 of 24
    correctly. Scores shift between
    replicates, the failure the interpretable-model project reports for run 3.
  * rep3 test traces share fewer segments (38 against 44) and have fewer contacts (102 against 143), which points
    to a batch effect.
* **The plain 6-layer GAT oversmoothed, and BatchNorm fixes it.** Over six layers the last-layer node-state norm
  grows from 8.6 to 93.7, and the within-trace cosine similarity rises from 0.26 (3 layers) to 0.77. With
  BatchNorm these are 3.5 and 0.21. A residual alone does not help.
* **Segment identity is needed, and it is not a leak.** The xyz-only GAT is near chance (0.532), while the
  mask-only control is exactly 0.500.
* **Random rotation helps the xyz GAT a little** (0.611 against 0.595 without it). Orientation carries no label
  signal: a gyration-tensor logistic regression scores 0.542 in the microscope frame and 0.539 invariant. The
  model trained without rotation still learns to use orientation: rotating its test traces lowers it from 0.598
  to 0.572.
* **Caveats.**
  * Validation is optimistic for models that keep their best epoch or C.
  * Architectures and settings were chosen on the validation sets of split seeds 0–2, so those test numbers may
    carry a little selection bias. The fresh seeds 3 and 4 give the same ranking, so the bias is small.
  * The 5-GNN ensemble's members were chosen on validation of seeds 0–2.

**Experiment folders (`experiments/`).** Models trained outside the package, each picked on validation of seeds
0–2 and then run once on seeds 3 and 4:

| folder | final model | mean val / test, seeds 0–2 | test, seeds 3 / 4 | audit |
|---|---|---|---|---|
| `hierarchy` | `pnb4_8`, windows of 4 and 8 with block-edge readouts (packaged as `--arch hier`) | 0.709 / 0.712 | 0.721 / 0.708 | seeds 0–4 reproduce exactly |
| `hybrid` | GraphSAGE residual on a cross-fitted contact-LR offset, 5 inits | 0.722 / 0.707 | 0.718 / 0.703 | valid, bit-exact |
| `pretrain` | geo GNN with segment-drop augmentation + 8-view test-time averaging | 0.706 / 0.696 | 0.731 / 0.686 | valid, bit-exact |
| `geometry` | continuous-filter GNN with local-frame angles, 3 inits | 0.705 / 0.688 | 0.736 / 0.698 | valid; the gain is mostly from init averaging |
| `interpretable` | faithful re-implementation of the interpretable pairwise GNN on our splits | 0.681 / 0.667 | 0.695 / 0.684 | fixed: 160-trace steps, all splits re-run |

`experiments/final/` holds the 5-GNN ensemble search, the comparison with the interpretable model, the `pnb4_8` ablations and the
leave-one-member-out results. `experiments/transfer/` holds the held-out-replicate diagnostics.
