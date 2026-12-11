"""Non-graph models on the same matched chr6 graphs and splits as train.py, with the same metrics.

distance  L2 logistic regression on each trace's 2,628 pairwise distances (segments a pair does not share are
          filled with the training median)
contact   the same on soft contacts sigmoid((contact_nm - d_ij) / 60 nm), missing pairs filled with the training mean
mask      logistic regression on which segments are present: a visibility-leak control, ROC-AUC 0.5 by construction
Features are standardised on train, and C is chosen on validation trace ROC-AUC from C_GRID.

    python -m chromatin2disease.baseline --out runs/baseline

Writes config.json, metrics.json ({model: {split: metrics}}) and val/test_predictions.csv (logit_<model> columns).
"""
import json
import time
import warnings
from pathlib import Path

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .graphs import SPLITS, load_dataset
from .train import evaluate, fmt, parse_args

C_GRID = (2e-5, 5e-5, 1e-4, 2e-4, 5e-4, 1e-3, 2e-3, 5e-3, 1e-2, 2e-2, 5e-2, 1e-1)


def features(graphs, n, scale):
    """Upper-triangle distances in nm (NaN where missing) and the presence mask."""
    iu = np.triu_indices(n, 1)
    dist, mask = np.full((len(graphs), len(iu[0])), np.nan), np.zeros((len(graphs), n))
    for k, g in enumerate(graphs):
        b, D, p = g.bin.numpy(), np.full((n, n), np.nan), g.pos.numpy().astype(np.float64) * scale
        D[np.ix_(b, b)] = np.linalg.norm(p[:, None] - p[None], axis=-1)
        dist[k], mask[k, b] = D[iu], 1
    return dist, mask


def fit(X, data, Cs):
    """Logistic regression for each C; keeps the one with the best validation trace AUC -> (C, logits per split)."""
    best = None
    for C in Cs:
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=3000))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            clf.fit(X["train"], data["train"][1].label)
        val = roc_auc_score(data["val"][1].label, clf.decision_function(X["val"]))
        if best is None or val > best[0]:
            best = (val, C, {k: clf.decision_function(v) for k, v in X.items()})
    return best[1], best[2]


def main(argv=None):
    args = parse_args(argv)
    data, info = load_dataset(args.seed, args.min_loci, args.contact_nm, args.test_replicate)
    raw = {k: features(data[k][0], len(info["starts"]), info["scale"]) for k in SPLITS}
    dist = {k: v[0] for k, v in raw.items()}
    soft = {k: 1 / (1 + np.exp(-(args.contact_nm - v) / 60.0)) for k, v in dist.items()}
    med, mean = np.nan_to_num(np.nanmedian(dist["train"], 0)), np.nan_to_num(np.nanmean(soft["train"], 0))
    models = {"distance": ({k: np.where(np.isnan(v), med, v) for k, v in dist.items()}, C_GRID),
              "contact": ({k: np.where(np.isnan(v), mean, v) for k, v in soft.items()}, C_GRID),
              "mask": ({k: v[1] for k, v in raw.items()}, (1.0,))}
    out = Path(args.out or f"runs/baseline_{time.strftime('%Y%m%d-%H%M%S')}")
    out.mkdir(parents=True, exist_ok=True)
    metrics, preds = {}, {k: data[k][1].copy() for k in ("val", "test")}
    for name, (X, Cs) in models.items():
        C, logit = fit(X, data, Cs)
        metrics[name] = {"C": C, **{k: evaluate(data[k][1], logit[k]) for k in SPLITS}}
        for k in preds:
            preds[k][f"logit_{name}"] = logit[k]
        for k in SPLITS:
            print(f"{name:8s} {k:5s} C {C:g}  {fmt(metrics[name][k])}")
    for k, df in preds.items():
        df.to_csv(out / f"{k}_predictions.csv", index=False)
    (out / "config.json").write_text(json.dumps(vars(args), indent=2))
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(f"saved to {out}")


if __name__ == "__main__":
    main()
