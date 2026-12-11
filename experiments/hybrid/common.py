"""Data helpers for experiments/hybrid (adapted from experiments/single/common.py).

load(seed)        repo load_dataset(seed, 37, 238.0) (visibility-matched split) with g.geo attached: the 75 invariant
                  node features of chromatin2disease.features, standardised with TRAIN-node statistics (raw features
                  cached in experiments/hybrid/cache/georaw_s<seed>.pt, regenerable).
soft_contacts()   per-trace 2,628 soft contacts sigmoid((238 - d_ij) / 60 nm) on all segment pairs i < j, missing pairs
                  filled with the TRAIN mean, standardised with TRAIN mean / sd (= runs/baseline 'contact' features).
contact_lr()      the repo contact LR (StandardScaler + L2 LR, C from runs/baseline*/metrics.json, which was chosen on
                  val by chromatin2disease.baseline) refitted here, plus 5-fold out-of-fold train logits grouped by pair.
"""
import json
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import torch

torch.set_num_threads(1)
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

from sklearn.exceptions import ConvergenceWarning  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402
from sklearn.model_selection import GroupKFold  # noqa: E402

from chromatin2disease.baseline import features as dist_features  # noqa: E402
from chromatin2disease.features import Standardiser, node_features  # noqa: E402
from chromatin2disease.graphs import SPLITS, load_dataset  # noqa: E402

N_BINS = 73


def repo_run(name, seed, rep=None):
    if rep:  # held-out replicate run, e.g. runs/baseline_rep3
        return ROOT / "runs" / f"{name}_{rep}"
    return ROOT / "runs" / (name if seed == 0 else f"{name}_s{seed}")


def load(seed, rep=None):
    cwd = os.getcwd()
    os.chdir(ROOT)
    try:
        data, info = load_dataset(seed, 37, 238.0, test_replicate=rep)
    finally:
        os.chdir(cwd)
    cache = HERE / "cache" / (f"georaw_{rep}.pt" if rep else f"georaw_s{seed}.pt")
    if cache.exists():
        raw = torch.load(cache, weights_only=False)
    else:
        t = time.time()
        raw = {k: [torch.tensor(node_features(g.pos.numpy(), g.bin.numpy(), info["scale"], 238.0)[0],
                                dtype=torch.float) for g in data[k][0]] for k in SPLITS}
        cache.parent.mkdir(exist_ok=True)
        torch.save(raw, cache)
        print(f"featurised in {time.time() - t:.0f}s", flush=True)
    for k in SPLITS:
        for g, f in zip(data[k][0], raw[k]):
            g.geo = f.clone()
    st = Standardiser().fit(data["train"][0])
    for k in SPLITS:
        st.transform(data[k][0])
    info["n_geo"] = data["train"][0][0].geo.shape[1]
    return data, info


def soft_contacts(data, info, d0=238.0, w=60.0):
    """{split: (traces, 2628) float32 standardised soft contacts}; all statistics from train."""
    dist = {k: dist_features(data[k][0], N_BINS, info["scale"])[0] for k in SPLITS}
    soft = {k: 1 / (1 + np.exp(-(d0 - v) / w)) for k, v in dist.items()}
    mean = np.nan_to_num(np.nanmean(soft["train"], 0))
    soft = {k: np.where(np.isnan(v), mean, v) for k, v in soft.items()}
    mu, sd = soft["train"].mean(0), soft["train"].std(0)
    sd[sd < 1e-8] = 1.0  # (StandardScaler leaves constant columns at 0 the same way)
    return {k: ((v - mu) / sd).astype(np.float32) for k, v in soft.items()}


def contact_lr(X, data, seed, folds=5, rep=None):
    """(C, full-train LR, {split: logit}) with train logits out-of-fold (GroupKFold by matched pair, C rescaled to
    keep the per-sample penalty)."""
    C = json.loads((repo_run("baseline", seed, rep) / "metrics.json").read_text())["contact"]["C"]
    meta = data["train"][1]
    y = meta.label.to_numpy()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        full = LogisticRegression(C=C, max_iter=3000).fit(X["train"], y)
        off = {k: full.decision_function(X[k]) for k in ("val", "test")}
        oof = np.zeros(len(y))
        for tr, te in GroupKFold(folds).split(X["train"], y, meta.pair.to_numpy()):
            m = LogisticRegression(C=C * len(y) / len(tr), max_iter=3000).fit(X["train"][tr], y[tr])
            oof[te] = m.decision_function(X["train"][te])
    off["train"] = oof
    print(f"contact LR C {C:g}: in-sample train AUC {roc_auc_score(y, full.decision_function(X['train'])):.4f}  "
          f"oof train {roc_auc_score(y, oof):.4f}  val {roc_auc_score(data['val'][1].label, off['val']):.4f}  "
          f"test {roc_auc_score(data['test'][1].label, off['test']):.4f}", flush=True)
    return C, full, off
