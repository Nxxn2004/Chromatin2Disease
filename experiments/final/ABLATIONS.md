# Ablations

All numbers are trace ROC-AUC on the visibility-matched CTCF chr6 split, `load_dataset(seed, 37, 238.0)`.
Jobs: `jobs.txt`, run with `bash experiments/final/queue.sh experiments/final/jobs.txt 3`. Logs are in `logs/`.

## 1. One-change ablations of pnb4_8 (best single GNN), seeds 0-2

Each row changes one thing in the frozen `pnb4_8` config (`experiments/hierarchy/run.py --config pnb4_8 --hp '<json>'
--name abl_<x>`). Split seeds and init seeds (torch seed 1000*seed) are the same as the final. Full table:
`ablations.csv`. Seed-to-seed spread of a single config is about 0.01, so |delta| < ~0.005 is noise.

| ablation | change (one line) | mean val | mean test | delta test |
|---|---|---|---|---|
| full | frozen pnb4_8 | 0.709 | 0.711 | 0 |
| flat | no domain level: segment MLP + E_seg -> mean pool + segment readout only | 0.683 | 0.677 | **-0.034** |
| no_block_readout | drop the per-window-pair linear readout on block embeddings E_cd | 0.685 | 0.680 | **-0.031** |
| win8_only | one branch (w=8); drop the w=4 branch | 0.698 | 0.699 | **-0.012** |
| win4_16 | branches w=4 + w=16 instead of 4 + 8 | 0.703 | 0.710 | -0.001 |
| no_pos_emb | no learned window-pair position embedding P_cd in E_cd | 0.709 | 0.710 | -0.002 |
| no_geo | 75 geo node features zeroed (segment input = E_seg only) | 0.702 | 0.710 | -0.001 |
| no_dropout | dropout 0.3 -> 0, input dropout 0.1 -> 0 | 0.707 | 0.711 | -0.001 |
| no_seg_readout | drop the per-segment linear readout | 0.706 | 0.711 | -0.000 |
| cut238 | domain-contact diagonal features at 238 nm only (not 150/238/400) | 0.706 | 0.711 | -0.000 |
| no_seg_id | no segment-identity embedding E_seg | 0.709 | 0.711 | -0.000 |
| no_domlayer | dom_layers 0: no edge-conditioned message passing between windows | 0.710 | 0.712 | +0.000 |
| no_dom_readout | drop the per-domain linear readout | 0.704 | 0.714 | +0.003 |

Not run, because the option is inert or unsupported in this config:
* "No chain edges" and "single segment-level contact cutoff" (`chain`, `rel_cut`) only affect the segment-level R-GCN.
  pnb4_8 has `seg_layers=0`, so neither changes the model.
* Learned or insulation pooling cannot be combined with block edges. Block edges need fixed, equal-size windows.

Reading: the signal is in the **block-edge path**. Each pair of windows gets an embedding of its full w x w block of
z-scored 238 nm soft contacts, and a linear readout sits on those embeddings. Removing that readout, or the whole domain
level, costs about 0.03 test AUC. This brings the model below the contact LR (0.695 mean test on the same seeds 0-2). The two window sizes help each
other: w=4 adds about 0.012 on top of w=8 alone. The domain message-passing layer, the domain and segment readouts, the
segment-identity embedding, the geo features, the extra contact cutoffs and dropout each change test by at most 0.003.
In practice pnb4_8 works as a non-linearly encoded, multi-resolution contact-map model, not as a deep hierarchical GNN.

## 2. Leave-one-member-out of the final 5-GNN ensemble

Members: hier = hierarchy pnb4_8, hyb = hybrid resid_sage_x5, frame = geometry frame2_i3, aug = pretrain augdrop3_tta8,
pair = runs/pair[_sX]. Combining uses `chromatin2disease.ensemble.combine` (equal weights, each member z-scored by its
own val logits). Scores come from `chromatin2disease.train.evaluate`. Script: `loo.py`, output: `loo.csv`.

| dropped | test s0 | s1 | s2 | s3 | s4 | mean val | mean test | mean test bag10 | delta test | rep3 val / test / bag10 |
|---|---|---|---|---|---|---|---|---|---|---|
| none (full) | 0.719 | 0.718 | 0.714 | 0.741 | 0.716 | 0.732 | 0.7215 | 0.956 | 0 | 0.744 / 0.597 / 0.753 |
| hier | 0.716 | 0.711 | 0.708 | 0.740 | 0.710 | 0.731 | 0.7172 | 0.953 | -0.0044 | 0.744 / 0.596 / 0.759 |
| hyb | 0.717 | 0.715 | 0.712 | 0.742 | 0.714 | 0.729 | 0.7200 | 0.953 | -0.0015 | 0.744 / 0.594 / 0.746 |
| frame | 0.717 | 0.720 | 0.716 | 0.736 | 0.713 | 0.731 | 0.7205 | 0.956 | -0.0010 | 0.742 / 0.597 / 0.757 |
| aug | 0.718 | 0.716 | 0.715 | 0.737 | 0.715 | 0.729 | 0.7200 | 0.956 | -0.0015 | 0.743 / 0.597 / 0.763 |
| pair | 0.719 | 0.715 | 0.711 | 0.741 | 0.716 | 0.731 | 0.7205 | 0.956 | -0.0010 | 0.741 / 0.596 / 0.747 |

(Mean val, mean test and bag10 average seeds 0-4.) Every member helps a little on average. pnb4_8 is the only member
whose removal costs more than 0.002 (-0.004, consistent on all 5 seeds). The other four overlap: dropping any one of
them costs 0.001-0.0015. On held-out rep3 the full ensemble reaches 0.597, and every leave-one-out variant falls in
0.594-0.597. That is no better than the contact LR (0.598).
