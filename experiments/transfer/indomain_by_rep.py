"""Per-replicate trace AUC of the random-split runs (replicate seen in training) next to the held-out-replicate AUC
(replicate unseen). Reads runs/*/ and experiments/transfer/*/ predictions only. Writes indomain_by_rep.json."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
out = {}
for name, runs, col in (("contact LR (package)", ["runs/baseline", "runs/baseline_s1", "runs/baseline_s2"], "logit_contact"),
                        ("hier GNN (package)", ["runs/hier", "runs/hier_s1", "runs/hier_s2"], "logit")):
    per = {r: [] for r in ("rep1", "rep2", "rep3")}
    for run in runs:
        for sp in ("val", "test"):
            df = pd.read_csv(ROOT / run / f"{sp}_predictions.csv")
            for r, g in df.groupby("replicate"):
                per[r].append(roc_auc_score(g.label, g[col]))
    out[name] = {"in_domain_by_rep_mean_of_6": {r: float(np.mean(v)) for r, v in per.items()},
                 "in_domain_by_rep_sd": {r: float(np.std(v)) for r, v in per.items()}}
held = {"contact LR (package)": {"rep1": "experiments/transfer/base_rep1", "rep2": "experiments/transfer/base_rep2", "rep3": "runs/baseline_rep3"},
        "hier GNN (package)": {r: f"experiments/hierarchy/runs/pnb4_8_{r}" for r in ("rep1", "rep2", "rep3")}}
for name, d in held.items():
    col = "logit_contact" if "LR" in name else "logit"
    out[name]["held_out"] = {r: float(roc_auc_score(*(lambda df: (df.label, df[col]))(pd.read_csv(ROOT / p / "test_predictions.csv"))))
                             for r, p in d.items()}
for name, e in out.items():
    print(name)
    for r in ("rep1", "rep2", "rep3"):
        print(f"  {r}: in-domain {e['in_domain_by_rep_mean_of_6'][r]:.3f} +- {e['in_domain_by_rep_sd'][r]:.3f}   held-out {e['held_out'][r]:.3f}")
(HERE / "indomain_by_rep.json").write_text(json.dumps(out, indent=2))
