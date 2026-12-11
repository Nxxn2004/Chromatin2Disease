"""Hybrid residual GNN: a GraphSAGE network that learns a correction on top of the linear soft-contact model.

    logit(G) = a * o_LR(G) + f_GNN(G)
    o_LR = contact LR logit, FIXED. Train traces get out-of-fold o (5 folds grouped by matched pair), val/test get the
    full-train LR. f's output layer is zero-initialised, so epoch 0 is exactly the LR.
f = chromatin2disease.model.ChromatinGNN with 75 invariant node features, GraphSAGE layers + BatchNorm + ELU, gate
readout + segment readout. Epoch (incl. epoch 0) chosen on val trace AUC; --inits initialisations are averaged.

    python experiments/hybrid/hybrid.py --seed 0 --name resid_sage_x5 --conv sage --inits 5    # final config
"""
import argparse
import json
import time

from common import HERE, SPLITS, contact_lr, load, np, soft_contacts, torch

import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from torch_geometric.loader import DataLoader

from chromatin2disease.model import ChromatinGNN
from chromatin2disease.train import evaluate


class GNN(ChromatinGNN):
    """ChromatinGNN with a zero-initialised output layer, so the hybrid starts as the contact LR."""

    def __init__(self, info, conv="sage", hidden=64, layers=2, dropout=0.2):
        super().__init__(73, hidden, layers, dropout, "elu", True, True, conv, "batch", False, info["n_geo"], True)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)


class Hybrid(nn.Module):
    def __init__(self, gnn, off_scale=1.0):
        super().__init__()
        self.gnn, self.off_scale = gnn, off_scale

    def forward(self, b):
        f = self.gnn(b)
        return f + self.off_scale * b.off, f


@torch.no_grad()
def predict(model, graphs):
    model.eval()
    return torch.cat([model(b)[0] for b in DataLoader(graphs, batch_size=256)]).numpy()


def lr_cached(X, data, seed, rep=None):
    path = HERE / "cache" / (f"lr_{rep}.pt" if rep else f"lr_s{seed}.pt")
    if path.exists():
        return torch.load(path, weights_only=False)
    out = contact_lr(X, data, seed, rep=rep)
    torch.save(out, path)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", default="resid", choices=["resid"], help="kept for the logged commands; resid only")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--rep", default=None, help="held-out test replicate (e.g. rep3); C from runs/baseline_<rep>")
    p.add_argument("--name", required=True)
    p.add_argument("--conv", default="sage", choices=["sage", "gat"])
    p.add_argument("--layers", type=int, default=2)
    p.add_argument("--hidden", type=int, default=64)
    p.add_argument("--dropout", type=float, default=0.2)
    p.add_argument("--wd", type=float, default=1e-4)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--patience", type=int, default=8)
    p.add_argument("--inits", type=int, default=1, help="average the logits of this many initialisations")
    p.add_argument("--off-scale", type=float, default=1.0, help="multiplier a of the LR offset")
    a = p.parse_args()
    t0 = time.time()
    data, info = load(a.seed, a.rep)
    X = soft_contacts(data, info)
    C, lr_model, off = lr_cached(X, data, a.seed, a.rep)
    for k in SPLITS:
        for i, g in enumerate(data[k][0]):
            g.off = torch.tensor([off[k][i]], dtype=torch.float)
    yv = data["val"][1].label.to_numpy()
    out = HERE / "runs" / (f"{a.name}_{a.rep}" if a.rep else f"{a.name}_s{a.seed}")
    out.mkdir(parents=True, exist_ok=True)
    finals, history = {k: [] for k in SPLITS}, []
    for init in range(a.inits):
        torch.manual_seed(1000 * a.seed + init)
        model = Hybrid(GNN(info, a.conv, a.hidden, a.layers, a.dropout), a.off_scale)
        opt = torch.optim.AdamW([dict(params=list(model.gnn.parameters()), lr=a.lr, weight_decay=a.wd)])
        best_v = roc_auc_score(yv, predict(model, data["val"][0]))
        best_ep, bad, hist = 0, 0, [dict(epoch=0, val=best_v)]
        state = {k: v.clone() for k, v in model.state_dict().items()}
        print(f"init {init} epoch 0 val {best_v:.4f}", flush=True)
        for epoch in range(1, a.epochs + 1):
            te = time.time()
            model.train()
            for b in DataLoader(data["train"][0], batch_size=a.batch_size, shuffle=True):
                logit, _ = model(b)
                loss = F.binary_cross_entropy_with_logits(logit, b.y)
                opt.zero_grad()
                loss.backward()
                opt.step()
            v = roc_auc_score(yv, predict(model, data["val"][0]))
            hist.append(dict(epoch=epoch, val=v))
            print(f"init {init} epoch {epoch:3d} loss {loss.item():.4f} val {v:.4f} ({time.time() - te:.0f}s)", flush=True)
            if v > best_v:
                best_v, best_ep, bad = v, epoch, 0
                state = {k: v_.clone() for k, v_ in model.state_dict().items()}
            else:
                bad += 1
                if bad >= a.patience:
                    break
        model.load_state_dict(state)
        for k in SPLITS:
            finals[k].append(predict(model, data[k][0]))
        history.append(dict(init=init, best_epoch=best_ep, best_val=best_v, hist=hist))
        print(f"init {init}: best epoch {best_ep} val {best_v:.4f}", flush=True)
    logit = {k: np.mean(v, 0) for k, v in finals.items()}
    metrics = {k: evaluate(data[k][1], logit[k]) for k in SPLITS}
    for k in ("val", "test"):
        data[k][1].assign(logit=logit[k]).to_csv(out / f"{k}_predictions.csv", index=False)
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    rec = dict(name=a.name, seed=a.seed, args=vars(a), C=C, metrics=metrics, history=history, secs=time.time() - t0)
    (out / "info.json").write_text(json.dumps(rec, indent=2))
    with open(HERE / "results.jsonl", "a") as fh:
        fh.write(json.dumps({k: v for k, v in rec.items() if k != "history"}) + "\n")
    for k in SPLITS:
        m = metrics[k]
        print(f"{k:5s} trace {m['trace_auc']:.4f}  bag10 {m.get('bag10_auc', float('nan')):.4f}  "
              f"bag50 {m.get('bag50_auc', float('nan')):.4f}")
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
