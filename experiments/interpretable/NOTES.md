# Interpretable pairwise GNN on our matched splits: notes

This folder re-implements the interpretable pairwise GNN of our companion project (`chromatin/model.py` `AdditivePairwise`,
`chromatin/training.py` `fit_model`, `reproduce.py`). The source was read on GitHub only, and nothing from it was
downloaded or run. The re-implementation is trained on our visibility-matched splits
(`load_dataset(seed, 37, 238.0, test_replicate=...)`), so it can be compared with our models on the same traces.

Files: `models.py` (model), `run.py` (training, ensembling, outputs), `run_all.sh` (all splits in sequence, one process
at a time), `summarize.py` (table, `results.json`, paired bootstraps in `compare.txt`). Each split's results are in
`runs/interp_<split>/`, and the training logs are in `logs/`. `dense_cache/` holds regenerable slot tensors.

## Reproduce

```bash
PY=/Users/worrawat/.miniconda3/envs/chromatin2disease/bin/python
export OMP_NUM_THREADS=1
$PY experiments/interpretable/run.py --split s0            # s0..s4 = split seed; rep1 / rep2 / rep3 = that replicate held out (seed 0)
bash experiments/interpretable/run_all.sh                  # every split, one after another; finished splits are skipped
$PY experiments/interpretable/run.py --split s0 --stop bag10 --tag bag10stop   # the original stop metric (bag-10 AUC on val)
$PY experiments/interpretable/summarize.py                 # table + chromatin2disease.compare against runs/
```

The runs are deterministic on CPU. A split takes 15 to 35 minutes on the shared laptop, depending on load. MPS was not used, because the
model is small (width 16), the batches are ragged, and the run is dominated by Python overhead.

## Faithfulness

| item | original | here | same? |
|---|---|---|---|
| pair state | per ordered pair (i, j): local = skip[r_ij] + contact_ids[{i,j}] (zero init, padding 0); message = basis_ij (9 path counts over k) @ (left ⊗ right) / sqrt(row sum = n); h = SiLU(Lin(SiLU(Lin([local ‖ message])))), width 16 | identical. The dense version was checked against a literal implementation (`pooled_reference`): max abs difference 1.5e-8 | yes |
| packing | compressed pair rows: contact pairs individually, the rest grouped by (relation, degrees, common neighbours) with mass = count / n² | dense mean over all n² pairs of the present loci. This is the same function, since the original grouping is lossless | equivalent |
| norm + readout | BatchNorm1d(16, affine=False) on the pooled state, then Linear(16, 1) | same; BN batch statistics come from the 160 traces of a step, as in the original | yes |
| parameter init | randn·0.25 for left/right, zeros for contact_ids, PyTorch defaults otherwise; same creation order | same | yes |
| optimiser | Adam lr 3e-3, weight_decay 1e-4 (L2), no scheduler, no clipping | same | yes |
| objective | each epoch, re-bag the train pairs within replicate into bags of 10 (seed `seed*10000+epoch`); `make_bags` returns (bag pair, condition, trace), i.e. one untreated and one auxin bag per bag pair; shuffle the **bag pairs** (`seed*100000+epoch`); a step is `bags[start:start+8].reshape(-1, 10)` = 8 bag pairs = 16 bags = **160 traces**; BCE on the mean of a bag's trace logits | same (`--batching pairs`, the default since the audit). The pre-audit runs shuffled single bags and used 8 bags = 80 traces per step; those runs (`--batching rows`) were removed | yes (fixed in audit) |
| epochs / stopping | at most 80; keep the best when the stop metric improves by > 1e-4; stop 12 epochs after the best | same | yes |
| stop metric | bag-10 ROC-AUC on a "stop" partition carved from the training data (bags seed 225) | default: **val trace ROC-AUC** (our protocol, as the task requires). `--stop bag10` uses the original metric on our val split | protocol choice |
| ensemble | seeds 11, 22, 33; trace logits averaged | same | yes |
| data split | original: train → fit / stop / calibration partitions, plus its own validation and test; graphs matched within each partition | our matched train / val / test from `load_dataset`. Val serves as both the stop set and the calibration set | **no, deliberately**: identical splits are the point of the benchmark |
| cutoff | `select_cutoff` (balanced accuracy on calibration bags of 10, ties closest to 0) applied to the test bags | same function, fitted on val bags of 10; reported in `cutoff.json` next to the counts at logit 0 | yes (on val) |
| held-out run | trained without run r; evaluated on train + validation traces of run r (the original's "development"), bags of 50 only | trained on rep≠r (our `test_replicate`); evaluated on all of rep r, bags of 10 and 50 | split differs |

With the pre-audit 80-trace batching, `--stop bag10` and `--stop trace` selected the same best epoch for all 6 inits on s0 and
rep3, so their predictions were identical (pre-audit batching, runs removed; not re-run with the 160-trace batching). The protocol choice of stop metric therefore does not change those results.

Why the counts at logit 0 are low: bag-level BCE combined with BatchNorm leaves trace logits with a large shared offset
(the ensemble's val-fitted cutoffs range from −9.9 to +15.0). The AUCs are unaffected, but the "correct at 0" counts
often sit near half the bags. The original correct counts use the original calibrated cutoff, so the comparable numbers are the
**correct at val cutoff** column.

## Results (3-seed ensemble, the original 160-trace batching; test unless noted)

| split | val trace | **test trace** | bag10 AUC | bag10 correct at 0 / at val cutoff | bag50 AUC | bag50 correct at 0 / at val cutoff |
|---|---|---|---|---|---|---|
| s0 | 0.690 | 0.681 | 0.926 |
| s1 | 0.684 | 0.662 | 0.908 |
| s2 | 0.669 | 0.658 | 0.891 |
| s3 | 0.671 | 0.695 | 0.943 |
| s4 | 0.684 | 0.684 | 0.925 |
| **mean s0–s4** | 0.680 | **0.676** | **0.919** |
| rep1 held out | 0.619 | 0.629 | 0.854 | 268 / 423 of 536 | 0.995 | 53 / 100 of 106 |
| rep2 held out | 0.681 | 0.627 | 0.821 | 126 / 181 of 252 | 0.974 | 25 / 35 of 50 |
| rep3 held out | 0.697 | 0.590 | 0.755 |

Single inits (`per_init.json`) score 0.654 to 0.699 test trace on s0–s4 and 0.574 to 0.639 held out, and stop at epochs
4 to 9. The 3-init average adds −0.000 to +0.008 test trace over the inits' mean.

Pre-audit numbers (80 traces per step; runs removed): test trace 0.680 / 0.664 / 0.660 / 0.691 /
0.680 (mean 0.675) on s0–s4, and 0.609 / 0.603 / 0.586 on rep1 / rep2 / rep3. The faithful batching leaves the matched
splits unchanged (mean +0.001) but raises the held-out replicates by +0.020 / +0.024 / +0.004.

**Reported numbers of the original (its split, `results/reference.json`):** bag10 AUC 0.868 (98/128 correct), bag50 0.992
(20/22). For its run 3 held out (development traces of run 3, bags of 50): AUC 0.900 (10/20 correct). Run 1: 0.946
(31/42), run 2: 0.997 (74/90). **The original reports no single-trace AUC** (checked README.md, REPORT.md and reference.json). On our
matched splits the re-implementation exceeds the originally reported bag numbers on every split seed: bag10 0.89 to 0.94 against
0.868, and 105 to 116 correct at the val cutoff against 98. The splits differ, so this shows that the re-implementation is
not weaker than the original. It does not show that our split is easier.

## Comparison with our models (same splits)

Our numbers come from `runs/<model>[_<split>]/metrics.json`. Δ is interpretable − ours on test trace AUC, from
`python -m chromatin2disease.compare experiments/interpretable/runs/interp_<split> runs/<model>` (paired bootstrap over
matched pairs, 2000 resamples). The raw lines are in `compare.txt`. rep1 and rep2 have no counterparts in `runs/`.

| split | interpretable re-impl: trace / bag10 / bag50 | contact LR: trace / bag10 (correct at 0) / bag50 (correct) | Δ vs contact LR |
|---|---|---|---|
| s0 | 0.681 / 0.926 / 0.992 | 0.701 / 0.937 (113) / 1.000 (22) | −0.020 (−0.038, −0.004) |
| s1 | 0.662 / 0.908 / 1.000 | 0.692 / 0.942 (111) / 1.000 (24) | −0.031 (−0.049, −0.014) |
| s2 | 0.658 / 0.891 / 0.975 | 0.693 / 0.938 (110) / 0.992 (20) | −0.035 (−0.053, −0.018) |
| s3 | 0.695 / 0.943 / 1.000 | 0.707 / 0.946 (109) / 1.000 (22) | −0.012 (−0.029, +0.005) |
| s4 | 0.684 / 0.925 / 1.000 | 0.700 / 0.926 (107) / 0.992 (21) | −0.016 (−0.032, +0.001) |
| **mean s0–s4** | **0.676 / 0.919 / 0.993** | 0.699 / 0.938 / 0.997 | −0.023 |
| rep3 held out | 0.590 / 0.755 / 0.965 | 0.598 / 0.771 (82) / 0.924 (18) | −0.008 (−0.029, +0.014) |

The interpretable model's correct counts at the val cutoff (107 / 105 / 106 / 116 / 105 of ~128) are about equal to the contact LR's counts
at logit 0 (107 to 113). On rep3 its count is 75, against 82 for the contact LR. The comparisons with the best single GNN
(hier pnb4_8) and the final 5-GNN ensemble are in `experiments/final/vs_interpretable.json` (script `vs_interpretable.py`).

## Takeaways

* On the identical matched splits, the re-implemented interpretable model is **below our contact logistic regression on all
  five split seeds** (−0.012 to −0.035 test trace AUC; the interval excludes 0 on 3 of 5). Bags of 10 show the same
  order: 0.919 mean, against 0.938 (contact LR). On bags of 50 every model is at about 1.0. The final 5-GNN ensemble
  beats it on all five seeds (+0.032 to +0.056, every interval excludes 0; `experiments/final/vs_interpretable.json`).
* With rep3 held out every model is at about 0.58–0.60 trace. The interpretable model's 0.590 is not distinguishable from contact LR
  (0.598); the interval includes 0. On bag50 AUC it is ahead of the contact LR (0.965 vs 0.924). The original rep3 result on the original split, 0.900
  (10/20), is in the same range.
* rep1 and rep2 held out: 0.629 and 0.627 trace, bag50 0.995 and 0.974. The hier GNN scores 0.665 and 0.638 there
  (`experiments/final/vs_interpretable.json`).
* A single-trace AUC is not reported upstream, so the trace-level comparison exists only here.

## Audit (independent re-check)

* **Bug found and fixed: minibatch composition.** The original `make_bags` returns an array of shape (bag pair, condition,
  trace); `fit_model` permutes the bag pairs and steps over `bags[start:start+8].reshape(-1, 10)`, so a step holds 8
  untreated + 8 auxin bags = 160 traces, and both conditions of a bag pair stay together. The pre-audit code shuffled
  single bags and took 8 of them (80 traces, unbalanced labels per step, BatchNorm statistics over 80 traces).
  `run.py --batching pairs` (now the default) does what the original does. All 8 splits were re-run with it (the superseded runs were removed).
* Everything else matched the GitHub source (`chromatin/model.py`, `pairwise.py`, `dataset.py`, `training.py`,
  `reproduce.py`): relation coding, the 9 path-count basis (including the original closed form for the other/other column),
  sqrt(row-sum) message scaling, contact embedding index `hi*(hi-1)//2+lo+1` on global locus ids, pair MLP, mass = 1/n²
  pooling, BatchNorm(affine=False) + Linear readout, Adam(3e-3, wd 1e-4), 80 epochs / patience 12 / min delta 1e-4,
  seeds 11/22/33, `select_cutoff`. Contacts are defined the same way (< 238 nm, |i−j| > 1) in `chromatin2disease.graphs`.
* Numeric checks: `pooled` and `pooled_reference` agree with an independent per-trace implementation of the original basis
  formula (non-zero contact embeddings) to 3e-8. `dense_cache/s0.pt` equals a fresh `load_dataset` conversion.
* No test tuning: hyperparameters are the original fixed values; early stopping and the cutoff use val only; test is scored once.
* Prediction CSVs have the same meta columns and row order as the package runs on s0–s4 and rep3; `evaluate` on the CSVs
  reproduces `metrics.json` exactly on all splits, and the CSV logits equal the mean of the 3 per-init logits in `logits.npz`.
* Determinism: `verify/interp_s0_pairs_seed11/` (seed 11 alone, s0, CPU) reproduces the seed-11 logits in
  `runs/interp_s0/logits.npz` bit-for-bit on train/val/test (test trace 0.6771). `verify/interp_s0_oldbatch_seed11/`
  does the same for the pre-audit batching (0.6726).
