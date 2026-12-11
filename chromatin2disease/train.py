"""Train the chromatin GNN (GAT or GraphSAGE) on visibility-matched CTCF chr6 graphs (auxin vs untreated) and report ROC-AUC.

    python -m chromatin2disease.train --out runs/gat                  # 3 GAT layers, ELU (defaults)
    python -m chromatin2disease.train --layers 1 --out runs/gat1      # interpretable 1-layer model
    python -m chromatin2disease.train --xyz-only --out runs/gat_xyz   # rotated xyz only, no segment information
    python -m chromatin2disease.train --conv sage --out runs/sage     # GraphSAGE mean aggregator instead of GAT
    python -m chromatin2disease.train --layers 6 --norm batch --out runs/gat6_bn   # deeper, with BatchNorm
    python -m chromatin2disease.train --test-replicate rep3 --out runs/gat_rep3    # test on a held-out replicate
    python -m chromatin2disease.train --no-rotation --out runs/gat_norot           # keep the microscope frame
    python -m chromatin2disease.train --geo --conv sage --layers 2 --norm batch --seg-readout --batch-size 32 \
        --epochs 50 --patience 10 --out runs/geo_sage                 # invariant geometric features + GraphSAGE
    python -m chromatin2disease.train --arch pair --layers 2 --batch-size 32 --epochs 40 --patience 10 \
        --out runs/pair                                               # pair-biased transformer (pairformer.py)
    python -m chromatin2disease.train --arch hier --out runs/hier     # segment -> window GNN (hiergnn.py, pnb4_8 defaults)

Metrics per split: ROC-AUC per trace, and per bag of 10 or 50 traces (mean logit of same-replicate, same-condition
traces; each auxin bag has an untreated counterpart bag made of the matched partners), with the number of bags
classified correctly at logit 0.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from torch_geometric.data import Batch
from torch_geometric.loader import DataLoader

from .features import add_geometry
from .graphs import SPLITS, load_dataset
from .hiergnn import HierGNN, contact_stats
from .model import CONVS, NORMS, ChromatinGNN, random_rotation
from .pairformer import PairTransformer

BAG_SIZES = (10, 50)
# defaults that depend on --arch; HIER_DEFAULTS are the hyperparameters of experiments/hierarchy config pnb4_8
DEFAULTS = dict(layers=3, hidden=64, dropout=0.2, patience=12, batch_size=10, weight_decay=1e-4)
HIER_DEFAULTS = dict(layers=1, hidden=32, dropout=0.3, patience=10, batch_size=64, weight_decay=1e-2)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--test-replicate", default=None, choices=["rep1", "rep2", "rep3"],
                   help="hold out this replicate as the test set (default: random 70/15/15 split)")
    p.add_argument("--min-loci", type=int, default=37, help="detected (and, for a pair, shared) segments required")
    p.add_argument("--contact-nm", type=float, default=238.0, help="contact threshold")
    p.add_argument("--arch", default="gnn", choices=["gnn", "pair", "hier"],
                   help="message-passing GNN (model.py), pair-biased transformer on the complete graph (pairformer.py) "
                        "or segment -> window GNN with block-edge readouts (hiergnn.py)")
    p.add_argument("--conv", default="gat", choices=CONVS,
                   help="GNN layer: GAT or GraphSAGE")
    p.add_argument("--layers", type=int, default=None, help="default 3; hier: window layers per branch, default 1")
    p.add_argument("--hidden", type=int, default=None, help="default 64; hier 32")
    p.add_argument("--norm", default="none", choices=NORMS, help="normalisation after each layer, before the activation")
    p.add_argument("--residual", action="store_true", help="add each layer's input back to its output")
    p.add_argument("--act", default="elu", choices=["elu", "none"], help="non-linearity after each layer")
    p.add_argument("--no-attn-leaky", dest="attn_leaky", action="store_false", help="GAT only: drop the LeakyReLU in the attention score")
    p.add_argument("--no-rotation", dest="rotate", action="store_false",
                   help="train on xyz in the microscope frame instead of randomly rotating each trace")
    p.add_argument("--xyz-only", dest="segment_info", action="store_false",
                   help="node input is only the rotated xyz: no genomic position, no segment embedding")
    p.add_argument("--geo", action="store_true",
                   help="GNN node input is rotation-invariant geometric features (features.py) instead of xyz")
    p.add_argument("--seg-readout", action="store_true", help="GNN: add a segment-specific linear readout")
    p.add_argument("--dropout", type=float, default=None, help="default 0.2; hier 0.3")
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--patience", type=int, default=None, help="default 12; hier 10")
    p.add_argument("--batch-size", type=int, default=None, help="default 10; hier 64")
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=None, help="AdamW weight decay, default 1e-4; hier 1e-2")
    p.add_argument("--seed", type=int, default=0, help="split and initialisation seed")
    p.add_argument("--out", default=None, help="run directory (default runs/<conv>_<time>)")
    args = p.parse_args(argv)
    gnn_only = {"--xyz-only": not args.segment_info, "--geo": args.geo, "--seg-readout": args.seg_readout,
                "--residual": args.residual, "--no-attn-leaky": not args.attn_leaky, "--conv": args.conv != "gat",
                "--norm": args.norm != "none", "--act": args.act != "elu"}
    if args.arch == "hier":  # invariant inputs only: geometric features are always on, rotation is meaningless
        gnn_only["--no-rotation"] = not args.rotate
    if args.arch in ("pair", "hier") and any(gnn_only.values()):
        p.error(f"--arch {args.arch} does not use {', '.join(k for k, v in gnn_only.items() if v)}")
    if not args.segment_info and (args.geo or args.seg_readout):
        p.error("--xyz-only excludes segment information, which --geo and --seg-readout use")
    defaults = HIER_DEFAULTS if args.arch == "hier" else DEFAULTS
    for k, v in defaults.items():
        if getattr(args, k) is None:
            setattr(args, k, v)
    return args


def prepare(args):
    """Matched graphs for the run's split, with geometric node features attached when the model uses them."""
    data, info = load_dataset(args.seed, args.min_loci, args.contact_nm, args.test_replicate)
    info["n_geo"] = add_geometry(data, info, args.contact_nm) if args.geo or args.arch == "hier" else 0
    if args.arch == "hier":  # z-score statistics of the window and block contacts, from training traces only
        info["hier_stats"] = contact_stats(data["train"][0], len(info["starts"]), float(info["scale"]))
    return data, info


def build_model(info, args):
    n, scale = len(info["starts"]), float(info["scale"])
    if args.arch == "pair":
        return PairTransformer(n, args.hidden, args.layers, args.dropout, scale)
    if args.arch == "hier":
        return HierGNN(n, info["n_geo"], scale, info["hier_stats"], args.hidden, args.dropout, args.layers)
    return ChromatinGNN(n, args.hidden, args.layers, args.dropout, args.act, args.attn_leaky, args.segment_info,
                        args.conv, args.norm, args.residual, info.get("n_geo", 0), args.seg_readout)


def shuffled_batches(graphs, batch_size):
    """One epoch of shuffled mini-batches (one torch.randperm, batches of size < 2 skipped), as the hierarchy
    experiment draws them; used for --arch hier so that a seed reproduces experiments/hierarchy exactly."""
    perm = torch.randperm(len(graphs)).tolist()
    for i in range(0, len(perm), batch_size):
        if len(perm[i:i + batch_size]) >= 2:
            yield Batch.from_data_list([graphs[j] for j in perm[i:i + batch_size]])


@torch.no_grad()
def predict(model, graphs):
    """Logits."""
    model.eval()
    if isinstance(model, HierGNN):  # iterating a DataLoader draws from the global RNG and would shift the next shuffle
        batches = (Batch.from_data_list(graphs[i:i + 256]) for i in range(0, len(graphs), 256))
    else:
        batches = DataLoader(graphs, batch_size=256)
    return torch.cat([model(b) for b in batches]).numpy()


def bags(meta, size, seed=0):
    """Bags of ``size`` matched pairs within a replicate -> (graph indices per bag, bag label)."""
    rng, out, labels = np.random.default_rng(seed), [], []
    for _, g in meta.groupby("replicate"):
        pairs = rng.permutation(g.pair.unique())
        for chunk in pairs[: len(pairs) // size * size].reshape(-1, size):
            sub = g[g.pair.isin(chunk)]
            for label in (0, 1):
                out.append(sub.index[sub.label == label].to_numpy())
                labels.append(label)
    return out, np.array(labels)


def evaluate(meta, logit):
    """Trace and bag ROC-AUC; bags also get the number classified correctly at logit 0."""
    m = {"trace_auc": roc_auc_score(meta.label, logit)}
    for size in BAG_SIZES:
        idx, y = bags(meta, size)
        if len(set(y)) == 2:
            s = np.array([logit[i].mean() for i in idx])
            m.update({f"bag{size}_auc": roc_auc_score(y, s), f"bag{size}_correct": int(((s > 0) == y).sum()),
                      f"bag{size}_total": len(y)})
    return m


def fmt(m):
    return "  ".join(f"{k} {v:.3f}" if isinstance(v, float) else f"{k} {v}" for k, v in m.items())


def main(argv=None):
    args = parse_args(argv)
    torch.manual_seed(args.seed)
    out = Path(args.out or f"runs/{args.conv}_{time.strftime('%Y%m%d-%H%M%S')}")
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(vars(args), indent=2))

    data, info = prepare(args)
    if args.arch == "hier":  # initialisation seed of experiments/hierarchy/run.py
        torch.manual_seed(1000 * args.seed)
    model = build_model(info, args)
    rotate = args.rotate and not args.geo and args.arch != "hier"  # geometric features are rotation invariant already
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    best, bad = -1, 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        batches = shuffled_batches(data["train"][0], args.batch_size) if args.arch == "hier" else \
            DataLoader(data["train"][0], batch_size=args.batch_size, shuffle=True)
        for b in batches:
            if rotate:  # orientation under the microscope should carry no information
                b.pos = random_rotation(b.pos, b.batch, b.num_graphs)
            loss = F.binary_cross_entropy_with_logits(model(b), b.y)  # matching balances the classes exactly
            opt.zero_grad()
            loss.backward()
            opt.step()
        val = roc_auc_score(data["val"][1].label, predict(model, data["val"][0]))
        print(f"epoch {epoch:3d}  loss {loss.item():.4f}  val trace AUC {val:.4f}", flush=True)
        if val > best:
            best, bad = val, 0
            torch.save(model.state_dict(), out / "best.pt")
        else:
            bad += 1
            if bad >= args.patience:
                break

    model.load_state_dict(torch.load(out / "best.pt"))
    metrics = {}
    for k in SPLITS:
        graphs, meta = data[k]
        logit = predict(model, graphs)
        metrics[k] = evaluate(meta, logit)
        print(f"{k:5s} {fmt(metrics[k])}")
        if k != "train":  # for ensemble.py and compare.py
            meta.assign(logit=logit).to_csv(out / f"{k}_predictions.csv", index=False)
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(f"saved to {out}")


if __name__ == "__main__":
    main()
