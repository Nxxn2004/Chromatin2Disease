"""Equal-weight ensemble of finished runs: each member's logits are z-scored with that member's own validation-logit
mean and standard deviation (no labels used), then averaged. Nothing is fitted, so validation stays a fair score.

    python -m chromatin2disease.ensemble runs/hier experiments/hybrid/runs/resid_sage_x5_s0 \
        experiments/geometry/runs/frame2_i3_s0 experiments/pretrain/runs/augdrop3_tta8_s0 runs/pair --out runs/ensemble5

A member is a run directory (column ``logit``) or ``<dir>:<model>`` for baseline.py runs (column ``logit_<model>``).
All members must come from the same split (same seed and --test-replicate). Writes metrics.json and
val/test_predictions.csv to --out.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .train import evaluate, fmt

KEYS = ["trace", "pair", "label", "replicate"]


def load_logits(member, split):
    """(meta, logits) of a run's predictions on ``split``."""
    run, _, model = member.partition(":")
    df = pd.read_csv(Path(run) / f"{split}_predictions.csv")
    return df, df[f"logit_{model}" if model else "logit"].to_numpy()


def combine(members, splits=("val", "test")):
    """{split: (meta, ensemble logits)}."""
    val = [load_logits(m, "val")[1] for m in members]
    out = {}
    for split in splits:
        loaded = [load_logits(m, split) for m in members]
        meta = loaded[0][0]
        assert all(m[KEYS].equals(meta[KEYS]) for m, _ in loaded), "members were run on different splits"
        z = [(logit - v.mean()) / v.std() for (_, logit), v in zip(loaded, val)]
        out[split] = meta.drop(columns=[c for c in meta if c.startswith("logit")]), np.mean(z, 0)
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("members", nargs="+")
    p.add_argument("--out", required=True)
    args = p.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    metrics = {}
    for split, (meta, logit) in combine(args.members).items():
        metrics[split] = evaluate(meta, logit)
        meta.assign(logit=logit).to_csv(out / f"{split}_predictions.csv", index=False)
        print(f"{split:5s} {fmt(metrics[split])}")
    (out / "config.json").write_text(json.dumps(vars(args), indent=2))
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(f"saved to {out}")


if __name__ == "__main__":
    main()
