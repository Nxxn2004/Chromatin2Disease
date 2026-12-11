# geometry: local-frame GNN (final config `frame2_i3`)

Direction: let the GNN see more 3D structure than pairwise distances while staying rotation invariant.
All commands run from the repo root with `OMP_NUM_THREADS=1` (scripts also call `torch.set_num_threads(1)`).
Data: `chromatin2disease.graphs.load_dataset(seed, 37, 238.0)` (visibility-matched split), unchanged.

## Files

| file | content |
|---|---|
| `common.py` | loads the split; attaches the repo's 75 standardised invariant node features (`add_geometry`) and the 238 nm contact + chain edges. Cache: `cache/data_seed*.pt` (regenerable, safe to delete). |
| `models.py` | `GeoMP`: continuous-filter layers whose filter also sees local-chain-frame angles. Docstring has the equations. |
| `run.py` | trains one config on one split seed (AdamW, BCE, batch 32, <= 50 epochs, early stop on **val trace AUC**, patience 10). `--inits k` or `--only-init i` for multi-init. Writes `runs/<tag>_s<seed>/` and appends to `results.jsonl`. |
| `combine.py` | averages the raw logits of separately trained inits (nothing fitted). |
| `queue.sh`, `finalize.sh` | sequential runner; paired bootstraps vs the contact LR for seeds 0-4 (output `final_<tag>.txt`). |

## Final model: `frame2_i3`

Node input `s_v^0 = MLP([x_v || geo_v]) + Emb(b_v)` (geo: 75 invariant features, x: the raw node scalar), H = 64.
Edges `E = {(u,v): d_uv < 238 nm, |b_u - b_v| > 1} U {chain edges, 1 and 2 steps}`.
Local chain frame at v (prev/next = neighbouring present segments):
`t_v = unit(p_next - p_prev)`, `n_v = unit(k_v - (k_v.t_v) t_v)` with `k_v = p_next + p_prev - 2 p_v`, `b_v = t_v x n_v`.
With `r = unit(p_u - p_v)`, the edge angles (DimeNet-lite: bond/torsion-type angles expressed in the two frames) are

`a_uv = [r.t_v, r.n_v, |r.b_v|, -r.t_u, -r.n_u, |r.b_u|, t_u.t_v, n_u.n_v, |t_u.b_v|]`

(|.| on every term with one b makes it mirror invariant too). Edge basis `e_uv = [RBF16(d_uv) || RBF16(log|b_u-b_v|) || a_uv]`.
Two layers of continuous-filter convolution:

`s_v <- Dropout_0.2(ELU(BN(W_s s_v + mean_{u in N(v)} (W s_u) * F(e_uv))))`, `F` = 2-layer SiLU MLP.

Readout: `logit = w^T ELU(sum_v softmax_v(g^T s_v) W_m s_v) + mean_v <w_{b_v}, s_v>` (softmax-gate pooling +
zero-initialised segment-specific readout). Exactly rotation invariant (checked numerically: max |diff| 9e-6 under a
random rotation, 0 under a mirror), so no augmentation. AdamW lr 1e-3, wd 1e-4. `_i3`: three inits (torch seeds
1000*seed + {0,1,2}), each early-stopped on val, raw logits averaged.

Selection: on seeds 0-2 mean val, `frame2` (0.701 single init; inits 0, 1, 2 on seed 0 give 0.719, 0.709, 0.711) was
the best single-init config; 3-init averaging raised it to 0.705, so `frame2_i3` was frozen. Seeds 3 and 4 were run
once afterwards.

## Results (trace ROC-AUC)

| seed | frame2_i3 val | frame2_i3 test | contact LR test | frame2_i3 - contact LR (95% CI) |
|---|---|---|---|---|
| 0 | 0.727 | 0.698 | 0.701 | -0.003 (-0.025, +0.019) |
| 1 | 0.700 | 0.683 | 0.692 | -0.009 (-0.033, +0.013) |
| 2 | 0.689 | 0.684 | 0.693 | -0.009 (-0.032, +0.014) |
| 3 (fresh) | 0.707 | **0.736** | 0.707 | +0.029 (+0.009, +0.050) |
| 4 (fresh) | 0.722 | **0.698** | 0.700 | -0.002 (-0.027, +0.021) |
| mean 0-2 | 0.705 | 0.688 | 0.695 | |

Test bag10 AUC of frame2_i3: 0.916 / 0.923 / 0.921 / 0.962 / 0.943; bag50 0.99-1.00.
Full bootstrap output: `final_frame2_i3.txt`. The `train` entry in `runs/frame2_i3_s*/metrics.json` averages only inits 1
and 2, because the plain init-0 runs did not save train predictions. It is a diagnostic only; val and test use all 3 inits.

Summary: frame2_i3 ties the contact LR except on seed 3. It is one of the five members of the final GNN ensemble
(experiments/final). Every model still overfits early (best epoch 6-15, train 0.74-0.86 vs val ~0.70): the limit is
data, not how much geometry the layer sees.

## Reproduce

```bash
PY=/Users/worrawat/.miniconda3/envs/chromatin2disease/bin/python; export OMP_NUM_THREADS=1
for s in 0 1 2 3 4; do
  $PY experiments/geometry/run.py --config frame2 --seed $s                  # init 0 -> runs/frame2_s$s
  $PY experiments/geometry/run.py --config frame2 --seed $s --only-init 1    # -> runs/frame2_init1_s$s
  $PY experiments/geometry/run.py --config frame2 --seed $s --only-init 2
  $PY experiments/geometry/combine.py --config frame2 --seed $s --k 3        # -> runs/frame2_i3_s$s
done
bash experiments/geometry/finalize.sh frame2_i3     # paired bootstrap vs contact LR
# (equivalently: run.py --config frame2 --seed $s --inits 3, sequential)
```

## Independent audit (verify/)

`verify/vrun.py` + `verify/chain.sh <seed>` re-run `frame2` inits 0, 1, 2 and `combine.py` with `verify/` as the working
folder (fresh feature cache, deleted afterwards; outputs in `verify/runs/`). Seeds 0 and 3 reproduce **bit-exactly**
(max |logit diff| 0 on val and test): seed 0 val 0.727 / test 0.698, seed 3 val 0.707 / test 0.736. No leakage found:
standardisers and `scale` fitted on train, only train graphs are trained on, val used only for early stopping and
selection, splits disjoint, pairs share node sets. With all 3 inits the train AUC is 0.827 (seed 0) and 0.803 (seed 3).
Caveat: the 3-init val numbers are optimistic (each init is early-stopped on val), so compare them only with other
multi-init val numbers.
