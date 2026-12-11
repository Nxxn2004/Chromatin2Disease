"""Paired bootstrap of the test trace ROC-AUC difference between two runs on the same split. Matched pairs are
resampled with replacement, so both traces of a pair stay together.

    python -m chromatin2disease.compare runs/hier runs/baseline:contact

Members are given as in ensemble.py. Prints AUC(A), AUC(B) and A - B with a 95% percentile interval.
"""
import argparse

import numpy as np
from sklearn.metrics import roc_auc_score

from .ensemble import KEYS, load_logits


def paired_bootstrap(meta, a, b, n=2000, seed=0):
    """(AUC difference a - b, 2.5% and 97.5% bootstrap quantiles)."""
    y, pairs = meta.label.to_numpy(), meta.pair.to_numpy()
    groups = [np.flatnonzero(pairs == p) for p in np.unique(pairs)]
    rng, diffs = np.random.default_rng(seed), []
    for _ in range(n):
        idx = np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])
        diffs.append(roc_auc_score(y[idx], a[idx]) - roc_auc_score(y[idx], b[idx]))
    return roc_auc_score(y, a) - roc_auc_score(y, b), *np.quantile(diffs, [0.025, 0.975])


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("a")
    p.add_argument("b")
    p.add_argument("--split", default="test", choices=["val", "test"])
    p.add_argument("--n", type=int, default=2000)
    args = p.parse_args(argv)
    (ma, a), (mb, b) = load_logits(args.a, args.split), load_logits(args.b, args.split)
    assert ma[KEYS].equals(mb[KEYS]), "runs were made on different splits"
    d, lo, hi = paired_bootstrap(ma, a, b, args.n)
    print(f"{args.split} trace AUC  A {roc_auc_score(ma.label, a):.3f}  B {roc_auc_score(mb.label, b):.3f}  "
          f"A - B {d:+.3f} (95% CI {lo:+.3f} to {hi:+.3f})")


if __name__ == "__main__":
    main()
