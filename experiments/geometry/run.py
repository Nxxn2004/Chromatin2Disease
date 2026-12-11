"""Train one named config of models.GeoMP on one split seed.

    python experiments/geometry/run.py --config frame2 --seed 0 [--inits 3]

AdamW (lr, wd from the config), batch 32, BCE, <= 50 epochs, early stopping on val trace AUC (patience 10), best-val
checkpoint per init. With --inits k the k inits (torch seeds 1000*seed + i) are trained independently and their
logits averaged. Writes runs/<config>[_i<k>]_s<seed>/{config.json, metrics.json, val/test_predictions.csv,
history.json} and appends a line to results.jsonl.
"""
import argparse
import json
import time

import common  # noqa: F401  (sets threads, sys.path)
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from torch_geometric.loader import DataLoader

from chromatin2disease.graphs import SPLITS
from chromatin2disease.train import evaluate, fmt
from models import GeoMP

BASE = dict(hidden=64, layers=2, radius=238, dropout=0.2, chiral=False, use_geo=True, lr=1e-3, wd=1e-4, epochs=50,
            patience=10, batch=32, inits=1)
CONFIGS = {
    "frame2": {},   # final: 2 local-frame layers; frame2_i3 = 3 inits averaged (run.py --inits 3, or combine.py)
}


def cfg_of(name):
    c = dict(BASE)
    c.update(CONFIGS[name])
    return c


@torch.no_grad()
def predict(model, graphs):
    model.eval()
    return torch.cat([model(b) for b in DataLoader(graphs, batch_size=256)]).numpy()


def train_one(data, info, c, tseed, log):
    torch.manual_seed(tseed)
    np.random.seed(tseed)
    model = GeoMP(info["n_geo"], c["hidden"], c["layers"], c["radius"], c["dropout"], c["chiral"], float(info["scale"]),
                  use_geo=c["use_geo"])
    opt = torch.optim.AdamW(model.parameters(), lr=c["lr"], weight_decay=c["wd"])
    best, bad, state, hist = -1.0, 0, None, []
    yv = data["val"][1].label.to_numpy()
    for ep in range(1, c["epochs"] + 1):
        t = time.time()
        model.train()
        for b in DataLoader(data["train"][0], batch_size=c["batch"], shuffle=True):
            loss = F.binary_cross_entropy_with_logits(model(b), b.y)
            opt.zero_grad()
            loss.backward()
            opt.step()
        val = roc_auc_score(yv, predict(model, data["val"][0]))
        hist.append(val)
        log(f"  init seed {tseed} epoch {ep:2d} val {val:.4f} ({time.time() - t:.0f}s)")
        if val > best:
            best, bad, state = val, 0, {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= c["patience"]:
                break
    model.load_state_dict(state)
    return {k: predict(model, data[k][0]) for k in SPLITS}, hist


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--inits", type=int, default=None)
    p.add_argument("--rep", default=None, help="held-out test replicate (e.g. rep3); run dir suffix _<rep>")
    p.add_argument("--only-init", type=int, default=None,
                   help="train just init i (torch seed 1000*seed+i) into runs/<config>_init<i>_s<seed>; combine.py merges")
    args = p.parse_args()
    c = cfg_of(args.config)
    if args.inits:
        c["inits"] = args.inits
    tag = args.config + (f"_i{c['inits']}" if c["inits"] > 1 else "")
    init_ids = list(range(c["inits"]))
    if args.only_init is not None:
        c["inits"], init_ids = 1, [args.only_init]
        tag = f"{args.config}_init{args.only_init}"
    out = common.HERE / "runs" / (f"{tag}_{args.rep}" if args.rep else f"{tag}_s{args.seed}")
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps({"config": args.config, "seed": args.seed, **c}
                                                | ({"rep": args.rep} if args.rep else {}), indent=2))
    logf = open(out / "train.log", "w")

    def log(msg):
        print(msg, flush=True)
        logf.write(msg + "\n")
        logf.flush()

    data, info = common.load(args.seed, args.rep)
    t0 = time.time()
    logits, hists, per_init = [], [], []
    for i in init_ids:
        lg, h = train_one(data, info, c, 1000 * args.seed + i, log)
        logits.append(lg)
        hists.append(h)
        per_init.append({k: float(roc_auc_score(data[k][1].label, lg[k])) for k in SPLITS})
        log(f"init {i}: " + "  ".join(f"{k} {v:.4f}" for k, v in per_init[-1].items()))
    metrics = {}
    for k in SPLITS:
        lg = np.mean([L[k] for L in logits], 0)
        metrics[k] = evaluate(data[k][1], lg)
        log(f"{k:5s} {fmt(metrics[k])}")
        if k != "train" or args.only_init is not None:
            data[k][1].assign(logit=lg).to_csv(out / f"{k}_predictions.csv", index=False)
    metrics["per_init"] = per_init
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    (out / "history.json").write_text(json.dumps(hists))
    row = {"tag": tag, "seed": args.seed, **({"rep": args.rep} if args.rep else {}), "minutes": round((time.time() - t0) / 60, 1),
           **{k: round(metrics[k]["trace_auc"], 4) for k in SPLITS}, "best_epochs": [int(np.argmax(h)) + 1 for h in hists]}
    with open(common.HERE / "results.jsonl", "a") as f:
        f.write(json.dumps(row) + "\n")
    log(json.dumps(row))


if __name__ == "__main__":
    main()
