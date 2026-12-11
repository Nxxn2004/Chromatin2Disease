"""Auditor checks: row alignment with runs/pair_sX, LR offsets vs runs/baseline contact logits, OOF offsets sanity."""
import sys, numpy as np, pandas as pd, torch
from pathlib import Path
from sklearn.metrics import roc_auc_score
R = Path(__file__).resolve().parents[3]
H = R / "experiments/hybrid"
for s in range(5):
    suf = "" if s == 0 else f"_s{s}"
    for k in ("val", "test"):
        me = pd.read_csv(H / f"runs/resid_sage_x5_s{s}/{k}_predictions.csv")
        gc = pd.read_csv(R / f"runs/pair{suf}/{k}_predictions.csv")
        bl = pd.read_csv(R / f"runs/baseline{suf}/{k}_predictions.csv")
        same = list(me.columns) == list(gc.columns) and (me[["trace", "pair", "label", "replicate"]].values == gc[["trace", "pair", "label", "replicate"]].values).all()
        lr = torch.load(H / f"cache/lr_s{s}.pt", weights_only=False)[2][k]
        r = np.corrcoef(lr, bl.logit_contact)[0, 1]
        print(f"s{s} {k}: rows {len(me)} aligned={same} cols={list(me.columns)==list(gc.columns)} "
              f"LR-vs-baseline corr {r:.6f} maxabs {np.abs(lr - bl.logit_contact).max():.2e} "
              f"AUC mine {roc_auc_score(me.label, me.logit):.4f} LR {roc_auc_score(bl.label, lr):.4f} baseline {roc_auc_score(bl.label, bl.logit_contact):.4f}")
