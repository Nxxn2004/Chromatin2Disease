# transfer: why held-out replicates are harder (diagnostics)

Task: CTCF chr6 (Hoxa) trace classification, auxin (1) vs untreated (0), on the visibility-matched graphs of
`load_dataset(0, 37, 238.0, test_replicate=r)` for r in rep1, rep2, rep3 (test = all matched pairs of r, val = 15% of
the other two). Metrics: `chromatin2disease.train.evaluate`. C is chosen on validation trace AUC; test is reported only.

## 1. Diagnosis: what differs between replicates (`diag.py`, `diag_reliab.py`, `diag_axes.py`, `indomain_by_rep.py`)

All numbers use the full matched set of each replicate (the test split of `test_replicate=r`).

| | rep1 | rep2 | rep3 |
|---|---|---|---|
| matched pairs | 2,687 | 1,265 | 625 |
| shared segments / contacts per trace | 42.6 / 138 | 47.1 / 154 | 38.2 / 102 |
| median d(s = 1), untreated → auxin (nm) | 213 → 233 | 250 → 264 | 228 → 232 |
| paired median log(Rg aux / untr) | +0.032 | −0.008 | +0.021 |
| AUC of Rg alone / of the contact count alone | 0.556 / 0.432 | 0.495 / 0.502 | 0.511 / 0.516 |
| segment pairs with paired \|t\| > 3 (of ~2,450; ~7 expected by chance) | 552 | 113 | 20 |
| split-half reliability of the auxin − untreated soft-contact map | 0.85 | 0.61 | 0.23 |
| z anisotropy E[dz²] / (E[dxy²]/2), near pairs, untreated / auxin | 1.09 / 1.14 | 1.15 / 1.04 | 1.22 / 1.24 |
| contact LR, 5-fold CV inside the replicate | 0.731 | 0.651 | 0.599 |
| package contact LR, replicate seen in training (random splits, mean of val+test of seeds 0-2) | 0.739 ± 0.018 | 0.661 ± 0.025 | 0.577 ± 0.039 |
| package contact LR, replicate held out | 0.659 | 0.633 | 0.598 |
| package hier GNN (pnb4_8), seen / held out | 0.752 / 0.665 | 0.665 / 0.638 | 0.583 / 0.587 |

Cross-replicate transfer of the contact LR (C = 1e-4; rows = training replicate, diagonal = 5-fold CV):

| train \ test | rep1 | rep2 | rep3 |
|---|---|---|---|
| rep1 | 0.731 | 0.619 | 0.596 |
| rep2 | 0.650 | 0.651 | 0.573 |
| rep3 | 0.592 | 0.598 | 0.599 |

Correlation of the auxin − untreated maps between replicates: rep1-rep2 0.57, rep1-rep3 0.26, rep2-rep3 0.29.
Corrected for the split-half reliability, these become 0.79, 0.59 and 0.77. A replicate-vs-rest classifier on soft contacts
reaches AUC 0.69 (rep1), 0.69 (rep2) and 0.77 (rep3), so the replicates differ clearly in their inputs.

What this means:

* **Most of the "drop" is not a generalisation failure.** rep3 has almost no auxin effect. Only 20 pairs pass |t| > 3,
  its effect map is mostly noise (reliability 0.23), and even with rep3 *in* the training set the contact LR scores
  only 0.577 on rep3 traces. Held out, it scores 0.598, which is no worse. rep2 loses 0.03. The random-split AUC of
  about 0.70 mixes replicates, and rep1 dominates that mix: it has 59% of the pairs and the strongest effect (0.74 on
  its own). So the 0.70 → 0.60 contrast compares the easiest replicate mix with the hardest single replicate.
* **The real gap is rep1 held out (0.74 → 0.66).** The training replicates then carry a weaker effect. A model trained
  on rep2 scores the same on rep1 (0.650) as on rep2 itself (0.651), so what rep2 teaches transfers fully. What is
  lost is rep1's own, stronger signal. Part of that signal is global decompaction (Rg +3%, 11% fewer contacts), and
  that part is absent in rep2 and rep3.
* **The class signal differs in magnitude and in its global-compaction part, not much in pattern.** Once noise is
  accounted for, the effect maps correlate at 0.6-0.8.
* **Imaging batch effects exist**, but they are not what limits AUC. z is stretched in rep3. In rep2 the two
  condition files have different z/xy anisotropy (1.15 vs 1.04, AUC 0.56 for anisotropy alone), probably because they
  were imaged separately. Removing z (in-plane distances only) or recalibrating it lowered the contact LR's AUC on every
  held-out replicate (an earlier screen whose code and runs were removed). rep3 also has fewer shared segments and contacts, so each of its traces carries less information.
* A linear model's trace AUC inside one replicate ignores any constant offset. Per-replicate mean shifts therefore
  cannot hurt it, which is why per-replicate standardisation changes nothing for the LR.

Files: `diag.py` (effect maps, transfer matrix, replicate-vs-rest classifier -> diag.json), `diag_reliab.py`
(split-half reliability -> diag_reliability.json), `diag_axes.py` (z anisotropy), `indomain_by_rep.py` (seen vs held-out
AUC per replicate -> indomain_by_rep.json), `common.py` (cached distance vectors in cache/), `base_rep1|2/` (package
contact LR with rep1 / rep2 held out).

