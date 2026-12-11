# experiments/pretrain: augmented geometric GNN (final config `augdrop3_tta8`)

**Idea.** The geometric GNN (75 invariant node features + continuous-filter layers) overfits early, so give it more
training data without leaking visibility: **re-cut every matched training pair to a random shared subset of its
segments each epoch** (`--aug-drop 0.3`), plus the same kind of re-cut at test time (TTA, 8 views).
The folder name is historical: label-free pretraining was tried here and dropped; only the augmented model is kept.

Selection over seeds 0-2 (val): plain augmentation 0.723 / 0.696 / 0.698 = **0.7059**; with TTA 0.728 / 0.698 / 0.694 =
**0.7064**. Pre-committed rule "keep TTA if mean val >= plain" -> TTA kept (the difference is negligible; plain test
numbers are in each run's metrics_plain.json).

## Final model `augdrop3_tta8` (frozen after seeds 0-2, then run once on 3 and 4)
Graph per trace: nodes = detected segments b_v (shared with the partner), x_v = b_v/72, g_v = the 75 rotation-invariant
geo features (features.node_features, standardised on matched train nodes); edges E = contacts (d_uv < 238 nm,
|b_u-b_v|>1) U chain edges (next 2 present segments).

    h_v^0     = W2 ELU(W1 [x_v ; g_v]) + E[b_v]
    m_v^l     = mean_{u in N(v)} (W^l h_u^{l-1}) * MLP_l([RBF_16(d_uv in nm) ; RBF_16(log|b_u-b_v|)])     (CFConv)
    h_v^l     = Dropout_0.2(ELU(BN(S^l h_v^{l-1} + m_v^l))),  l = 1, 2,  hidden 64
    h_G       = ELU( sum_v softmax_v(a . h_v^2) M h_v^2 )
    logit     = w . Dropout(h_G) + c + mean_v <s_{b_v}, h_v^2>        (s initialised to 0)
Training: BCE, AdamW lr 1e-3 wd 1e-4, batch 32, <= 50 epochs, early stop on plain val trace AUC (patience 10).
**Augmentation:** every epoch each matched pair (A, B) is re-cut to the same random subset of its shared segments:
keep each segment independently with prob 1 - r, r ~ U(0, 0.3) per pair (all kept if < 20 remain); coordinates
re-centred, contacts and geo features recomputed (common.cut_graph). Both traces of a pair always keep identical node
sets, so visibility stays label-free.
**TTA:** logit = mean over the original graph and 7 such pair-consistent re-cuts (val/test pairs come from the
matched split; the subset is drawn without labels).

## Per-seed results (test trace AUC; paired bootstrap 95% CI of the difference over matched pairs)
| seed | val | test | vs contact LR |
|---|---|---|---|
| 0 | 0.728 | 0.702 | +0.000 (-0.022, +0.021) |
| 1 | 0.698 | 0.700 | +0.007 (-0.014, +0.029) |
| 2 | 0.694 | 0.686 | -0.007 (-0.030, +0.016) |
| 3 (fresh) | 0.709 | 0.731 | +0.024 (+0.005, +0.044) |
| 4 (fresh) | 0.740 | 0.685 | -0.015 (-0.040, +0.010) |

Mean seeds 0-2: val 0.706, test 0.696 (contact LR test 0.695). Mean fresh seeds 3-4: test 0.708 (contact LR 0.704).
Seed 4 overfit more (train 0.859, best epoch 23, val 0.740 but test 0.685). Held-out rep3: runs/augdrop3_tta8_rep3.
It is one of the five members of the final GNN ensemble (experiments/final).

## Reproduce (from the repo root; OMP_NUM_THREADS=1, ~10 min/run on an idle core)
    PY=/Users/worrawat/.miniconda3/envs/chromatin2disease/bin/python
    for s in 0 1 2 3 4; do $PY experiments/pretrain/finetune.py --seed $s --name augdrop3_tta8 --aug-drop 0.3 --tta 8 --save; done
    bash experiments/pretrain/post.sh augdrop3_tta8      # paired bootstrap vs contact LR -> logs/post_augdrop3_tta8.log
    $PY experiments/pretrain/summarize.py                # table of results.jsonl
Runs are deterministic on CPU.

## Files
common.py (data, pair re-cuts, model `Net`; its unused mask token / decoder / projection heads stay so seeds and saved
weights reproduce), finetune.py (training with --aug-drop and --tta), queue.sh, post.sh, summarize.py, results.jsonl,
runs/augdrop3_tta8_<split>/ ({val,test}_predictions.csv, metrics.json, metrics_plain.json, best.pt), logs/.

## Independent audit (verify/)
`verify/run_verify.py` re-ran finetune.main() unchanged on seeds 0 and 3 with outputs under verify/; predictions match
the recorded runs, and `verify/post_verify.sh` reproduces the bootstrap table above (post_orig.log, post_audit2.log).

## Caveats
- Versus the contact LR it is a tie on average; individual CIs exclude 0 only on seed 3.
- TTA contributes almost nothing (+0.0005 mean val); the gain is the training-time re-cut augmentation.
