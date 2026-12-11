"""Leave-one-member-out ablation of the final 5-GNN ensemble (chromatin2disease.ensemble.combine, equal weights,
each member z-scored by its own val logits). Seeds 0-4, plus rep3 when all members have a _rep3 run.

    python experiments/final/loo.py   (from the repo root) -> experiments/final/loo.csv
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd

from chromatin2disease.ensemble import combine
from chromatin2disease.train import evaluate

E = "experiments"
MEMBERS = {"hier": E + "/hierarchy/runs/pnb4_8_{t}", "hyb": E + "/hybrid/runs/resid_sage_x5_{t}",
           "frame": E + "/geometry/runs/frame2_i3_{t}", "aug": E + "/pretrain/runs/augdrop3_tta8_{t}",
           "pair": "runs/pair{suf}"}


def path(k, t):
    suf = "" if t == "s0" else f"_{t}"
    return MEMBERS[k].format(t=t, suf=suf)


rows = []
tags = ["s0", "s1", "s2", "s3", "s4"] + (["rep3"] if all(Path(path(k, "rep3"), "test_predictions.csv").exists()
                                                       for k in MEMBERS) else [])
for t in tags:
    for drop in [None] + list(MEMBERS):
        ms = [path(k, t) for k in MEMBERS if k != drop]
        out = combine(ms)
        mv, mt = evaluate(*out["val"]), evaluate(*out["test"])
        rows.append(dict(split=t, dropped=drop or "none (full)", val_trace=mv["trace_auc"], test_trace=mt["trace_auc"],
                         test_bag10=mt["bag10_auc"]))
df = pd.DataFrame(rows)
df.to_csv(Path(E) / "final" / "loo.csv", index=False)
seeds = df[df.split.str.startswith("s")]
summ = seeds.groupby("dropped", sort=False)[["val_trace", "test_trace", "test_bag10"]].mean()
full = summ.loc["none (full)"]
summ["d_test"] = summ.test_trace - full.test_trace
summ["d_val"] = summ.val_trace - full.val_trace
pt = seeds.pivot(index="dropped", columns="split", values="test_trace").loc[summ.index]
print(pd.concat([pt.round(3), summ.round(4)], axis=1).to_string())
if "rep3" in tags:
    print(df[df.split == "rep3"].round(4).to_string(index=False))
