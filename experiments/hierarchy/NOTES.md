# experiments/hierarchy: multi-scale (segment -> window) GNNs; final config `pnb4_8`

Data: `chromatin2disease.graphs.load_dataset(seed, 37, 238.0[, test_replicate])`, the visibility-matched split,
unchanged. `data.py` turns each trace into dense 73-slot tensors and caches them in `cache/s<seed>.pt` or
`cache/rep_<rep>.pt`:
* g in R^{73x75}: the 75 invariant node features of `chromatin2disease.features.add_geometry`, standardised with
  train-node statistics.
* m in {0,1}^73: which segments are present.
* D in R^{73x73}: pairwise 3D distances in nm.

Selection used val trace AUC on split seeds 0-2. The frozen config was then run once on seeds 3 and 4 and on the
held-out replicates (`jobs_final.txt`).

## pnb4_8 architecture (run.py, `CONFIGS["pnb4_8"]` on top of `BASE`)

H = 32, `seg_layers = 0`, two parallel domain branches with fixed windows w in {4, 8}. Each branch uses
`block=True, dom_mode="edge"`, one domain layer and all three readouts. Let s(d; c) = sigmoid((c - d) / (c/4)).

Segments (no message passing at this level):

    h_i = m_i * ( W2 ELU(W1 Drop_0.1(g_i)) + E_seg[i] )                          i = 1..73

Branch w (K_4 = 19, K_8 = 10 windows; S in {0,1}^{73xK}, S_ic = 1 iff segment i is in window c = [c*w, c*w + w)):

    n_c   = sum_i S_ic m_i,   q_c = [n_c > 0.5],   pi_c = n_c / sum_d n_d
    B^r_cd = mean_{i in c, j in d, i != j, both present} s(D_ij; r),     r in {150, 238, 400} nm
    Bz    = (B - mu_B) / sd_B                                             (mu_B, sd_B per entry, TRAIN traces)
    u_c^0 = q_c * ( sum_i S_ic m_i h_i / n_c + E_dom[c] + L([Bz^r_cc]_r) )
  Block edges: one per window pair (c, d), built from the full w x w block of z-scored 238 nm soft contacts
    Z_ij  = m_i m_j (s(D_ij; 238) - mu_ij) / sd_ij                         (mu_ij, sd_ij from TRAIN traces)
    z_cd  = [vec Drop_0.1(Z_{c,d block}) ; vec (m m^T)_{c,d block}]     in R^{2 w^2}
    E_cd  = p_cd * ELU( sym( MLP(z_cd) + P_cd ) ),   sym(A) = (A + A^T)/2,   p_cd = [block has a present pair]
  One edge-conditioned domain layer:
    u_c   = q_c * Drop_0.3( ELU( LN( W_0 u_c^0 + mean_{d: q_d} E_cd (.) V u_d^0 ) ) )      (mean includes d = c)
  Branch outputs:
    f_w   = [ sum_c pi_c u_c ;  sum_cd p_cd E_cd / sum_cd p_cd ]                                   (2H features)
    l_w   = sum_c pi_c <a_c, u_c>  +  sum_cd p_cd <W^blk_cd, E_cd> / sum_cd p_cd                   (linear readouts)

Readout (n = number of present segments; the linear readout weights a, W^blk and s are zero-initialised):

    logit = w^T Drop_0.3( ELU([ (1/n) sum_i h_i ; f_4 ; f_8 ]) ) + b  +  (1/n) sum_i <s_i, h_i>  +  l_4 + l_8

Training: BCE, AdamW (lr 1e-3, wd 1e-2), batch 64, at most 60 epochs, early stopping on val trace AUC (patience 10),
best-val weights restored. One init, torch seed 1000 * split seed. Because there are no segment layers, every branch
input (B, Z blocks) is precomputed once (`can_fast`).

`rel_cut` and `chain` in the config are inert: they only feed the segment-level R-GCN, and `seg_layers = 0`.
The non-diagonal entries of Bz are unused in `edge` mode; only the diagonal enters, through L.

**How domain boundaries are formed.** The "domains" are fixed, contiguous windows of w = 4 or 8 segments by segment
index (`window_assign`). They do not depend on the data, so they use no val or test data. The only data-dependent
quantities in a branch are the z-scoring statistics (mu_B, sd_B, mu_ij, sd_ij). `branch_stats(bc, dat["train"])` in
`train_one` computes them from training traces only, as `data.py` does for the geo standardiser. Val labels are used
only for early stopping and model selection. Test labels are used only for scoring.

## Results (trace ROC-AUC; bag = mean logit of 10 / 50 same-replicate, same-condition traces)

| split | train | val | test | test bag10 | test bag50 | contact LR val / test |
|---|---|---|---|---|---|---|
| s0 | 0.777 | 0.728 | 0.705 | 0.941 | 1.000 | 0.712 / 0.701 |
| s1 | 0.784 | 0.701 | 0.714 | 0.959 | 1.000 | 0.702 / 0.692 |
| s2 | 0.801 | 0.698 | 0.716 | 0.945 | 1.000 | 0.689 / 0.693 |
| s3 (fresh) | 0.810 | 0.710 | 0.721 | 0.962 | 1.000 | 0.697 / 0.707 |
| s4 (fresh) | 0.809 | 0.724 | 0.708 | 0.941 | 1.000 | 0.724 / 0.700 |
| rep1 held out | 0.835 | 0.641 | 0.665 | 0.907 | 0.999 | 0.650 / 0.659 |
| rep2 held out | 0.809 | 0.700 | 0.638 | 0.888 | 1.000 | 0.708 / 0.633 |
| rep3 held out | 0.788 | 0.726 | 0.587 | 0.716 | 0.944 | 0.717 / 0.598 |

Mean test: seeds 0-2 = 0.711, seeds 3-4 = 0.715. For replicates, val is 15% of the other two replicates. Replicate
pairing is inferred, not taken from 4DN metadata. On rep1 and rep2, pnb4_8 is 0.005-0.006 above the contact LR. On rep3
it is 0.011 below. Run dirs: `runs/pnb4_8_<split>/`. Contact LR: `runs/baseline[_sX|_rep3]` and
`experiments/final/baseline_rep{1,2}`. Paired bootstraps vs the contact LR and the 3-member ensemble (contact LR + pnb4_8 + pair,
`ens/ens3h_*`): `final_compare.txt`, `post.sh`. Ablations: `experiments/final/ABLATIONS.md`. Removing the block-edge readout or the whole domain level costs
about 0.03 test AUC. The domain message-passing layer adds nothing measurable.

The s0 run dir was exported from the cached dev run (`export_cached.py`). A re-run with the current code reproduced it
(val 0.728 / test 0.705), and `python -m chromatin2disease.train --arch hier` reproduces seeds 0-4 exactly.

## Reproduce

```bash
cd experiments/hierarchy
PY=/Users/worrawat/.miniconda3/envs/chromatin2disease/bin/python; export OMP_NUM_THREADS=1
for s in 0 1 2 3 4; do $PY run.py --config pnb4_8 --seed $s --save; done          # -> runs/pnb4_8_s$s
for r in rep1 rep2 rep3; do $PY run.py --config pnb4_8 --seed 0 --rep $r --save; done   # -> runs/pnb4_8_$r
bash post.sh pnb4_8                     # paired bootstrap vs contact LR + ens3h -> logs/post_pnb4_8.txt
$PY summarize.py                        # table of results.jsonl
# ablation: $PY run.py --config pnb4_8 --seed 0 --name abl_x --hp '{"dom_layers": 0}'   (see experiments/final/jobs.txt)
```
Every run appends to `results.jsonl` and saves its raw logits to `cache/preds/<name>_<tag>.npz`. Note: before
2026-12-09, `--rep` always tagged its outputs `rep3`. It now uses the replicate name, so the rep1 and rep2 runs land
in their own dirs. rep3 runs are unaffected.
