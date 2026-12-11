"""Train the augmented geometric GNN (common.Net) on the matched training graphs.

    python experiments/pretrain/finetune.py --seed 0 --name augdrop3_tta8 --aug-drop 0.3 --tta 8 --save   # final

Recipe: AdamW lr 1e-3 wd 1e-4, batch 32, BCE, <= 50 epochs, early stopping on val trace AUC (patience 10), best-val
weights restored.
--aug-drop p  each epoch, re-cut every matched training pair to a random subset of its shared segments (drop a
           U(0, p) fraction, the SAME subset for both traces of the pair, so visibility stays label-free) and
           recompute its geo features
--tta k    average the logits over the original graph and k-1 pair-consistent random re-cuts (drop U(0, --tta-p))
Writes runs/<name>_s<seed>/{val,test}_predictions.csv, metrics.json, config.json and appends results.jsonl.
"""
import argparse
import copy
import json
import time

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from torch_geometric.loader import DataLoader

from common import HERE, Net, cut_graph, load, set_threads
from chromatin2disease.graphs import SPLITS
from chromatin2disease.train import evaluate, fmt


@torch.no_grad()
def predict(model, graphs):
    model.eval()
    return torch.cat([model(b) for b in DataLoader(graphs, batch_size=256)]).numpy()


def augment_pairs(graphs, scale, st, p, rng):
    """Re-cut each matched pair (consecutive graphs 2k, 2k+1 share segments) to the same random segment subset."""
    out = []
    for k in range(0, len(graphs), 2):
        g0, g1 = graphs[k], graphs[k + 1]
        b = g0.bin.numpy()
        n = len(b)
        drop = rng.uniform(0, p)
        keep = rng.random(n) >= drop
        if keep.sum() < 20:
            keep[:] = True
        for g in (g0, g1):
            P = g.pos.numpy().astype(np.float64) * scale
            out.append(cut_graph(P[keep], b[keep], float(g.y), scale, st))
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--rep", default=None, help="held-out test replicate (e.g. rep3); run dir suffix _<rep>")
    p.add_argument("--name", required=True)
    p.add_argument("--aug-drop", type=float, default=0.0)
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--patience", type=int, default=10)
    p.add_argument("--bs", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--wd", type=float, default=1e-4)
    p.add_argument("--dropout", type=float, default=0.2)
    p.add_argument("--hidden", type=int, default=64)
    p.add_argument("--init-seed", type=int, default=None, help="torch seed (default: --seed)")
    p.add_argument("--tta", type=int, default=0, help="test-time augmentation: average logits over the original graph "
                   "and TTA-1 pair-consistent random re-cuts (drop U(0, --tta-p)); early stopping still uses plain val")
    p.add_argument("--tta-p", type=float, default=0.3)
    p.add_argument("--save", action="store_true", help="save best weights to the run dir (best.pt)")
    a = p.parse_args()
    set_threads()
    torch.manual_seed(a.seed if a.init_seed is None else a.init_seed)
    rng = np.random.default_rng(a.seed + 7)
    t_start = time.time()
    data, info, st = load(a.seed, a.rep)
    scale = float(info["scale"])
    tg = data["train"][0]
    tm = data["train"][1]
    assert (tm.pair.to_numpy()[0::2] == tm.pair.to_numpy()[1::2]).all()  # graphs come in matched pairs
    n_geo = tg[0].geo.shape[1]
    model = Net(n_geo, hidden=a.hidden, dropout=a.dropout, scale=scale)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
    best, bad, best_state, hist = -1, 0, None, []
    for epoch in range(1, a.epochs + 1):
        t0 = time.time()
        model.train()
        train_graphs = augment_pairs(tg, scale, st, a.aug_drop, rng) if a.aug_drop else list(tg)
        for b in DataLoader(train_graphs, batch_size=a.bs, shuffle=True):
            loss = F.binary_cross_entropy_with_logits(model(b), b.y)
            opt.zero_grad()
            loss.backward()
            opt.step()
        val = roc_auc_score(data["val"][1].label, predict(model, data["val"][0]))
        hist.append(val)
        print(f"epoch {epoch:3d}  loss {loss.item():.4f}  val trace AUC {val:.4f}  {time.time() - t0:.0f}s", flush=True)
        if val > best:
            best, bad, best_state, best_ep = val, 0, copy.deepcopy(model.state_dict()), epoch
        else:
            bad += 1
            if bad >= a.patience:
                break
    model.load_state_dict(best_state)
    out = HERE / "runs" / (f"{a.name}_{a.rep}" if a.rep else f"{a.name}_s{a.seed}")
    out.mkdir(parents=True, exist_ok=True)
    metrics, plain = {}, {}
    trng = np.random.default_rng(a.seed + 999)
    for k in SPLITS:
        graphs, meta = data[k]
        logit = predict(model, graphs)
        if a.tta > 1:
            plain[k] = evaluate(meta, logit)
            views = [logit] + [predict(model, augment_pairs(graphs, scale, st, a.tta_p, trng)) for _ in range(a.tta - 1)]
            logit = np.mean(views, 0)
        metrics[k] = evaluate(meta, logit)
        print(f"{k:5s} {fmt(metrics[k])}", flush=True)
        meta.assign(logit=logit).to_csv(out / f"{k}_predictions.csv", index=False)
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    if plain:
        (out / "metrics_plain.json").write_text(json.dumps(plain, indent=2))
        print("plain (no TTA): " + "  ".join(f"{k} {plain[k]['trace_auc']:.4f}" for k in SPLITS), flush=True)
    if a.save:
        torch.save(model.state_dict(), out / "best.pt")
    (out / "config.json").write_text(json.dumps(vars(a), indent=2))
    rec = {"name": a.name, "seed": a.seed, "best_epoch": best_ep, "minutes": (time.time() - t_start) / 60,
           **{f"{k}_auc": metrics[k]["trace_auc"] for k in SPLITS},
           **{f"{k}_auc_plain": plain[k]["trace_auc"] for k in plain}, "val_curve": hist, "args": vars(a)}
    with open(HERE / "results.jsonl", "a") as f:
        f.write(json.dumps(rec) + "\n")


if __name__ == "__main__":
    main()
