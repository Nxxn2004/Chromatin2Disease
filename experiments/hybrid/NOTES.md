# experiments/hybrid: residual GraphSAGE on top of the contact LR (final config `resid_sage_x5`)

Data: `load_dataset(seed, 37, 238.0)` visibility-matched split (unchanged). The config was selected on **val trace
AUC, split seeds 0-2** and frozen before it was run on seeds 3 and 4 (each run once).

## Model (hybrid.py)

Notation: G a trace graph, c(G) in R^2628 the soft contacts sigmoid((238 - d_ij)/60 nm) of all segment pairs i<j,
missing pairs filled with the train mean, standardised with train mean/sd (= the repo `contact` features).
o_LR(G) = beta^T c(G) + beta_0 is the repo contact LR (L2, C taken from runs/baseline*/metrics.json, where it was
chosen on val).

`logit(G) = o_LR(G) + f_GNN(G)`, o_LR fixed.
- Train traces get **out-of-fold** offsets: GroupKFold(5) by matched pair over the training split, each fold scored
  by an LR fitted on the other 4 folds (C rescaled by N/N_fold to keep the per-sample penalty). Val/test offsets come
  from the LR fitted on the whole training split. No val/test labels are used anywhere except early stopping.
- f_GNN = `chromatin2disease.model.ChromatinGNN` with invariant geometric node features and GraphSAGE layers:
  ```
  h_v^0     = MLP([x_v || g_v]) + E[seg_v]                       g_v = 75 invariant geo features (train-standardised)
  h_v^{l+1} = Dropout(ELU(BN(W_s^l h_v^l + W^l mean_{u in N(v)} h_u^l)))     l = 0,1 ; N = contacts < 238 nm
  h_G       = ELU(sum_v softmax_v(a^T h_v^L) M h_v^L)
  f_GNN(G)  = w^T h_G + b + mean_v <U[seg_v], h_v^L>               w, b, U initialised to 0  =>  epoch 0 == LR
  ```
  hidden 64, 2 layers, dropout 0.2, AdamW lr 1e-3 wd 1e-4, batch 32, <=40 epochs, patience 8, BCE on the summed logit.
  The epoch (including epoch 0 = plain LR) is chosen on val trace AUC.
- `x5`: 5 independent initialisations (torch seeds 1000*seed + k), each early-stopped on val, logits averaged.
  Averaging 5 inits gave +0.007 val over a single init (resid_sage: val s0-2 .729 / .712 / .703).

Takeaways
* The LR term carries most of the signal; the GNN adds a small but consistent correction: +0.02 val (optimistic, since
  epoch and inits are chosen on val) and ~+0.01 test. Early stopping picks 1-11 epochs, so f stays a small correction.

## Final: resid_sage_x5, all seeds

Train AUC uses the out-of-fold offsets. Test diffs: paired bootstrap over matched pairs, 95% CI (logs/finalize.log).

| seed | train | val | test | LR test | test - LR |
|---|---|---|---|---|---|
| 0 | .755 | .742 | .708 | .701 | +.007 (-.007, +.020) |
| 1 | .749 | .715 | .707 | .692 | +.015 (+.005, +.025) |
| 2 | .768 | .709 | .707 | .693 | +.014 (+.003, +.024) |
| 3 | .782 | .723 | .718 | .707 | +.011 (-.001, +.023) |
| 4 | .741 | .734 | .703 | .700 | +.002 (-.007, +.012) |

Mean test: seeds 0-2 0.707 (LR 0.695); seeds 3-4 0.710 (LR 0.704). Held-out rep3 (logs in experiments/final/logs):
runs/resid_sage_x5_rep3. The model beats the contact LR on 5/5 seeds, but only by +0.002 to +0.015 (CI excludes 0 on
seeds 1, 2). It is one of the five members of the final GNN ensemble (experiments/final).

## Reproduce

```
cd experiments/hybrid
PY=/Users/worrawat/.miniconda3/envs/chromatin2disease/bin/python; export OMP_NUM_THREADS=1
$PY prep.py 0 1 2 3 4                       # caches: geo features + contact LR + out-of-fold offsets
for s in 0 1 2 3 4; do $PY hybrid.py --name resid_sage_x5 --seed $s --conv sage --inits 5; done
bash finalize.sh resid_sage_x5              # paired bootstrap vs contact LR -> logs/finalize.log
$PY summarize.py                            # table of results.jsonl
```

Files: hybrid.py (model), common.py (data, soft contacts, cross-fitted LR), runs/resid_sage_x5_<split>/
(val/test_predictions.csv, metrics.json, info.json), logs/, results.jsonl. cache/ holds regenerable caches
(georaw_*.pt geo features, lr_*.pt LR + offsets); delete freely, prep.py rebuilds them.

## Independent audit (verify/)

Re-ran resid_sage_x5 from scratch (fresh caches) on seeds 0 and 3 via `verify/run_verify.py` (same model code, outputs
redirected to verify/): val/test 0.7418/0.7081 and 0.7225/0.7182, bit-identical predictions and offsets. Bootstrap
comparisons (verify/compare_all.log) reproduce the table above. Prediction rows match the package runs
(trace/pair/label/replicate, column order; `verify/check_align.py`); val/test LR offsets equal runs/baseline[_sX]
logit_contact (max |diff| < 2e-3). No leakage found.
