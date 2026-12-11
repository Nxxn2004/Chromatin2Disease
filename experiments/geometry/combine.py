"""Multi-init averaging from separately trained inits (same as run.py --inits k, but the inits can run in parallel).

    python experiments/geometry/combine.py --config frame2_d4 --seed 0 --k 3

Members: init 0 = runs/<config>_s<seed> (the plain single-init run, torch seed 1000*seed) or runs/<config>_init0_s<seed>,
init i>0 = runs/<config>_init<i>_s<seed>. Raw logits are averaged (no z-scoring, nothing fitted). Writes
runs/<config>_i<k>_s<seed>/{val,test}_predictions.csv and metrics.json. The train entry is evaluated on the averaged
train logits of the inits that saved train_predictions.csv (the older plain init-0 runs did not; "train_inits" lists
which were used), so it is a diagnostic only.
"""
import argparse
import json
from pathlib import Path

import common  # noqa: F401
import numpy as np
import pandas as pd

from chromatin2disease.train import evaluate, fmt

KEYS = ["trace", "pair", "label", "replicate"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--k", type=int, default=3)
    p.add_argument("--rep", default=None, help="held-out replicate runs (<config>..._<rep>)")
    a = p.parse_args()
    R = common.HERE / "runs"
    sfx = a.rep if a.rep else f"s{a.seed}"
    dirs = []
    for i in range(a.k):
        cands = [R / f"{a.config}_init{i}_{sfx}"] + ([R / f"{a.config}_{sfx}"] if i == 0 else [])
        d = next((c for c in cands if (c / "test_predictions.csv").exists()), None)
        assert d is not None, f"missing init {i}"
        dirs.append(d)
    out = R / f"{a.config}_i{a.k}_{sfx}"
    out.mkdir(exist_ok=True)
    metrics = {"members": [str(d.relative_to(common.HERE)) for d in dirs]}
    for split in ("train", "val", "test"):
        use = [d for d in dirs if (d / f"{split}_predictions.csv").exists()]
        dfs = [pd.read_csv(d / f"{split}_predictions.csv") for d in use]
        for df in dfs[1:]:
            assert df[KEYS].equals(dfs[0][KEYS]), "inits were run on different splits"
        lg = np.mean([df.logit.to_numpy() for df in dfs], 0)
        metrics[split] = evaluate(dfs[0], lg)
        if split == "train":
            metrics["train_inits"] = len(use)
        else:
            dfs[0].assign(logit=lg).to_csv(out / f"{split}_predictions.csv", index=False)
        print(f"{split:5s} ({len(use)} inits) {fmt(metrics[split])}")
    metrics["per_init"] = [json.loads((d / "metrics.json").read_text()).get("per_init", [None])[0] for d in dirs]
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    row = {"tag": f"{a.config}_i{a.k}", "seed": a.seed, **({"rep": a.rep} if a.rep else {}), "combined": True,
           **{k: round(metrics[k]["trace_auc"], 4) for k in ("train", "val", "test")}}
    with open(common.HERE / "results.jsonl", "a") as f:
        f.write(json.dumps(row) + "\n")
    print(json.dumps(row))


if __name__ == "__main__":
    main()
