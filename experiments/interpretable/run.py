"""The interpretable pairwise GNN, re-implemented and trained as in the original chromatin/training.py, on our matched splits.

    python experiments/interpretable/run.py --split s0          # split seed 0 (s0..s4), or rep1 / rep2 / rep3 held out (seed 0)

Training (the original fit_model): seeds 11, 22, 33; Adam lr 3e-3, weight decay 1e-4 (L2, not decoupled), no clipping, no
scheduler. Each epoch the train pairs are re-bagged within replicate into bags of 10 matched pairs (seed
seed * 10000 + epoch); each bag gives one untreated row and one auxin row of 10 traces; rows are shuffled
(seed * 100000 + epoch) as bag pairs (both conditions of a bag stay together); a step takes 8 bag pairs = 16 rows =
160 traces (original: bags[start:start+8].reshape(-1, 10) on (bag pair, condition, trace) arrays); the bag logit is the mean of its 10 trace scores; loss = BCE
of bag logits. At most 80 epochs; keep the state when the stop metric improves by > 1e-4; stop 12 epochs after the
best. Stop metric: --stop trace (default, our protocol: val trace ROC-AUC) or bag10 (original: bag-of-10 AUC on fixed
bags, seed 225, here of the val split). The 3 models' logits are averaged (original ensemble_logits).

Writes experiments/interpretable/runs/interp_<split>[_<tag>]/: config.json, metrics.json (evaluate of the ensemble on
train/val/test), per_init.json, val/test_predictions.csv (graph meta + logit, as the package runs), cutoff.json (the original
select_cutoff fitted on val bag10 scores and applied to test bags), logits.npz (per-init logits).
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse
import copy
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

torch.set_num_threads(1)
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

from chromatin2disease.graphs import SPLITS, load_dataset  # noqa: E402
from chromatin2disease.train import bags as eval_bags, evaluate  # noqa: E402
from models import N_BINS, AdditivePairwise  # noqa: E402

SEEDS = (11, 22, 33)
HP = dict(lr=3e-3, weight_decay=1e-4, bag=10, bags_per_step=8, epochs=80, patience=12, min_delta=1e-4, width=16)


def split_args(name):
    if name.startswith("s"):
        return int(name[1:]), None
    assert name in ("rep1", "rep2", "rep3"), name
    return 0, name


def dense(graphs, meta):
    N = len(graphs)
    A = torch.zeros(N, N_BINS, N_BINS, dtype=torch.bool)
    bins, n = torch.zeros(N, N_BINS, dtype=torch.long), torch.zeros(N, dtype=torch.long)
    for k, g in enumerate(graphs):
        b = g.bin
        A[k, b[g.edge_index[0]], b[g.edge_index[1]]] = True
        bins[k, :len(b)], n[k] = torch.sort(b).values, len(b)
    return dict(A=A, bins=bins, n=n, y=torch.tensor(meta.label.to_numpy(), dtype=torch.float))


def load(name):
    cache = HERE / "dense_cache" / f"{name}.pt"
    if cache.exists():
        return torch.load(cache, weights_only=False)
    seed, rep = split_args(name)
    cwd = os.getcwd()
    os.chdir(ROOT)
    try:
        data, _ = load_dataset(seed, 37, 238.0, test_replicate=rep)
    finally:
        os.chdir(cwd)
    out = {k: (dense(*data[k]), data[k][1]) for k in SPLITS}
    cache.parent.mkdir(exist_ok=True)
    torch.save(out, cache)
    return out


def batch(d, idx, device):
    """Present loci of each trace, padded to the batch maximum -> (M, A, bins) on device."""
    n = d["n"][idx]
    T = int(n.max())
    bins = d["bins"][idx, :T]
    M = torch.arange(T)[None] < n[:, None]
    A = d["A"][idx][torch.arange(len(idx))[:, None, None], bins[:, :, None], bins[:, None, :]]
    A = A & M[:, :, None] & M[:, None, :]
    return M.to(device), A.to(device), bins.to(device)


@torch.no_grad()
def predict(model, d, device, bs=128):
    model.eval()
    order = torch.argsort(d["n"])
    out = torch.empty(len(order))
    for s in range(0, len(order), bs):
        idx = order[s:s + bs]
        out[idx] = model(*batch(d, idx, device)).float().cpu()
    return out.numpy()


def make_bags(meta, size, seed):
    """Original make_bags: within each replicate shuffle the pairs, cut into bags of ``size`` pairs; each bag gives an
    untreated row and an auxin row of trace (graph) indices -> (rows, size), row labels."""
    rng, rows, labels = np.random.default_rng(seed), [], []
    for _, g in meta.groupby("replicate", sort=True):
        pairs = rng.permutation(np.sort(g.pair.unique()))
        for chunk in pairs[: len(pairs) // size * size].reshape(-1, size):
            sub = g.set_index("pair").loc[chunk]
            for label in (0, 1):
                s = sub[sub.label == label]
                rows.append(s["_row"].to_numpy())
                labels.append(label)
    return np.array(rows), np.array(labels)


def stop_score(kind, meta, logit):
    if kind == "trace":
        return roc_auc_score(meta.label, logit)
    rows, y = make_bags(meta.assign(_row=np.arange(len(meta))), HP["bag"], 225)
    return roc_auc_score(y, logit[rows].mean(1))


def fit_model(seed, data, stop, device, log, batching="pairs"):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    model = AdditivePairwise(HP["width"]).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=HP["lr"], weight_decay=HP["weight_decay"])
    tr, trm = data["train"]
    trm = trm.assign(_row=np.arange(len(trm)))
    vd, vm = data["val"]
    best, best_epoch, best_state = -1.0, 0, None
    for epoch in range(1, HP["epochs"] + 1):
        model.train()
        t0, losses = time.time(), []
        rows, labels = make_bags(trm, HP["bag"], seed * 10000 + epoch)
        rng = np.random.default_rng(seed * 100000 + epoch)
        if batching == "pairs":
            # Original: make_bags returns (bag pair, condition, trace); the shuffle permutes bag pairs and a step takes
            # bags[start:start + 8].reshape(-1, 10), i.e. 8 bag pairs = 16 rows (8 untreated + 8 auxin) = 160 traces
            P = len(rows) // 2
            perm = rng.permutation(P)
            rows = rows.reshape(P, 2, -1)[perm].reshape(2 * P, -1)
            labels = labels.reshape(P, 2)[perm].reshape(-1)
            k = 2 * HP["bags_per_step"]
        else:  # pre-audit version: rows shuffled individually, 8 rows = 80 traces per step (not the original)
            perm = rng.permutation(len(rows))
            rows, labels = rows[perm], labels[perm]
            k = HP["bags_per_step"]
        for s in range(0, len(rows), k):
            mb = rows[s:s + k]
            logit = model(*batch(tr, torch.as_tensor(mb.ravel()), device)).reshape(-1, HP["bag"]).mean(1)
            loss = F.binary_cross_entropy_with_logits(logit, torch.as_tensor(labels[s:s + k], dtype=torch.float,
                                                                             device=device))
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(loss.item())
        score = stop_score(stop, vm, predict(model, vd, device))
        mark = ""
        if score > best + HP["min_delta"]:
            best, best_epoch, best_state, mark = score, epoch, copy.deepcopy(model.state_dict()), " *"
        log(f"  seed {seed} epoch {epoch:3d} loss {np.mean(losses):.4f} val {stop} {score:.4f} "
            f"({time.time() - t0:.0f}s){mark}")
        if epoch - best_epoch >= HP["patience"]:
            break
    model.load_state_dict(best_state)
    model.eval()
    return model, best_epoch


def select_cutoff(truth, logits):
    """Original select_cutoff: maximise TP * N_neg + TN * N_pos over candidate cutoffs (positive if logit >= cutoff);
    among ties take the cutoff closest to 0."""
    truth = np.asarray(truth).astype(bool)
    u = np.unique(logits)
    cands = np.concatenate([[u[0] - 1e-6], (u[1:] + u[:-1]) / 2, [u[-1] + 1e-6], [0.0]])
    npos, nneg = truth.sum(), (~truth).sum()
    obj = np.array([((logits >= c) & truth).sum() * nneg + ((logits < c) & ~truth).sum() * npos for c in cands])
    top = cands[obj == obj.max()]
    return float(top[np.argmin(np.abs(top))])


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True)
    ap.add_argument("--stop", default="trace", choices=["trace", "bag10"])
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--tag", default="")
    ap.add_argument("--batching", default="pairs", choices=["pairs", "rows"],
                    help="pairs = the original (8 bag pairs = 160 traces per step); rows = pre-audit (8 rows = 80 traces)")
    ap.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    ap.add_argument("--out", default="", help="parent folder for the run dir and its log (default: runs/ and logs/)")
    args = ap.parse_args(argv)
    name = f"interp_{args.split}" + (f"_{args.tag}" if args.tag else "")
    out = (Path(args.out) if args.out else HERE / "runs") / name
    out.mkdir(parents=True, exist_ok=True)
    logdir = Path(args.out) if args.out else HERE / "logs"
    logdir.mkdir(exist_ok=True)
    logf = open(logdir / f"{name}.log", "a")

    def log(msg):
        print(msg, flush=True)
        logf.write(msg + "\n")
        logf.flush()

    seed, rep = split_args(args.split)
    cfg = dict(split=args.split, split_seed=seed, test_replicate=rep, min_loci=37, contact_nm=238.0, stop=args.stop,
               batching=args.batching,
               seeds=args.seeds, device=args.device, **HP)
    (out / "config.json").write_text(json.dumps(cfg, indent=2))
    log(f"=== {name} {cfg}")
    device = torch.device(args.device)
    data = load(args.split)
    log("  " + "  ".join(f"{k} {len(data[k][1])} graphs" for k in SPLITS))
    per_init, logits = [], {k: [] for k in SPLITS}
    for s in args.seeds:
        t0 = time.time()
        model, ep = fit_model(s, data, args.stop, device, log, args.batching)
        res = dict(seed=s, best_epoch=ep, minutes=(time.time() - t0) / 60)
        for k in SPLITS:
            lg = predict(model, data[k][0], device)
            logits[k].append(lg)
            res[k] = evaluate(data[k][1], lg)
        per_init.append(res)
        log(f"  seed {s}: best epoch {ep}  " + "  ".join(f"{k} {res[k]['trace_auc']:.4f}" for k in SPLITS)
            + f"  ({res['minutes']:.1f} min)")
    ens = {k: np.mean(logits[k], 0) for k in SPLITS}
    metrics = {k: evaluate(data[k][1], ens[k]) for k in SPLITS}
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    (out / "per_init.json").write_text(json.dumps(per_init, indent=2))
    for k in ("val", "test"):
        data[k][1].assign(logit=ens[k]).to_csv(out / f"{k}_predictions.csv", index=False)
    np.savez(out / "logits.npz", **{f"{k}_{s}": v for k in SPLITS for s, v in zip(args.seeds, logits[k])})
    # The original calibrated cutoff: fitted on bag-of-10 scores of a held-aside set (here val), applied to test bags
    vidx, vy = eval_bags(data["val"][1], 10)
    cut = select_cutoff(vy, np.array([ens["val"][i].mean() for i in vidx]))
    cal = dict(cutoff=cut, source="val bag10 (chromatin2disease.train.bags, seed 0)")
    for size in (10, 50):
        idx, y = eval_bags(data["test"][1], size)
        sc = np.array([ens["test"][i].mean() for i in idx])
        cal[f"test_bag{size}_correct_at_cutoff"] = int(((sc >= cut) == y).sum())
        cal[f"test_bag{size}_correct_at_0"] = int(((sc > 0) == y).sum())
        cal[f"test_bag{size}_total"] = len(y)
    (out / "cutoff.json").write_text(json.dumps(cal, indent=2))
    t = metrics["test"]
    log(f"ENSEMBLE {name}: " + "  ".join(f"{k} {metrics[k]['trace_auc']:.4f}" for k in SPLITS)
        + f"  test bag10 {t.get('bag10_auc', float('nan')):.3f} ({t.get('bag10_correct')}/{t.get('bag10_total')})"
        + f"  bag50 {t.get('bag50_auc', float('nan')):.3f} ({t.get('bag50_correct')}/{t.get('bag50_total')})"
        + f"  cutoff {cut:+.3f}: bag10 {cal['test_bag10_correct_at_cutoff']} bag50 {cal['test_bag50_correct_at_cutoff']}")


if __name__ == "__main__":
    main()
