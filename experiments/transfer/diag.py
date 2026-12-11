"""Diagnostics: what differs between replicates, and does the class signal itself differ?

Uses the test split of load_dataset(0, 37, 238, test_replicate=r) = all matched pairs of replicate r.
Writes diag.json and prints a summary.
"""
import json
import warnings

import numpy as np
from scipy.stats import pearsonr, spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

from common import HERE, REPS, SEP, load

warnings.filterwarnings("ignore")


def soft(d, t=238.0, w=60.0):
    return 1 / (1 + np.exp(-(t - d) / w))


def rg(d):
    """Radius of gyration from pairwise distances over present segments: Rg^2 = sum_{i<j} d^2 / n^2."""
    n = (1 + np.sqrt(1 + 8 * (~np.isnan(d)).sum(1))) / 2
    return np.sqrt(np.nansum(d ** 2, 1) / n ** 2)


R = {r: load(r)[0]["test"] for r in REPS}
out = {"per_rep": {}}
print("rep  class  n  nodes  contacts  Rg(nm)  d(s=1) d(s=2) d(s=5) d(s=10) d(s=20) d(s=40)")
for r, D in R.items():
    d, y, meta = D["d"], D["y"], D["meta"]
    cont = np.nansum((d < 238) & (SEP > 1), 1)
    g = rg(d)
    for c in (0, 1):
        m = y == c
        row = dict(n=int(m.sum()), nodes=float(meta.n_nodes[m].mean()), contacts=float(cont[m].mean()),
                   rg_median=float(np.median(g[m])),
                   **{f"d_s{s}": float(np.nanmedian(d[m][:, SEP == s])) for s in (1, 2, 5, 10, 20, 40)})
        out["per_rep"][f"{r}_{c}"] = row
        print(r, c, " ".join(f"{v:.1f}" if isinstance(v, float) else str(v) for v in row.values()))
    # paired class effect on Rg (partners share node sets)
    order = meta.sort_values(["pair", "label"]).index.to_numpy().reshape(-1, 2)
    lr = np.log(g[order[:, 1]] / g[order[:, 0]])
    out["per_rep"][f"{r}_rg_logratio_aux_vs_untr"] = float(np.median(lr))
    out["per_rep"][f"{r}_rg_auc"] = float(roc_auc_score(y, g))
    out["per_rep"][f"{r}_contacts_auc"] = float(roc_auc_score(y, cont))
    print(f"{r}: paired median log(Rg aux/untr) {np.median(lr):+.3f}  AUC(Rg) {roc_auc_score(y, g):.3f}  "
          f"AUC(#contacts) {roc_auc_score(y, cont):.3f}")

# per-pair effect maps: paired mean difference of soft contacts (aux - untr), and per-pair standardised effect
eff = {}
for r, D in R.items():
    s, meta = soft(D["d"]), D["meta"]
    order = meta.sort_values(["pair", "label"]).index.to_numpy().reshape(-1, 2)
    diff = s[order[:, 1]] - s[order[:, 0]]
    cnt = (~np.isnan(diff)).sum(0)
    mu, sd = np.nanmean(diff, 0), np.nanstd(diff, 0)
    eff[r] = np.where(cnt >= 50, mu / (sd + 1e-9) * np.sqrt(cnt), np.nan)  # paired t statistic
    eff[r + "_mean"] = mu
    print(f"{r}: |paired t| > 3 for {np.nansum(np.abs(eff[r]) > 3)} of {np.isfinite(eff[r]).sum()} pairs")
out["effect_corr"] = {}
for a in range(3):
    for b in range(a + 1, 3):
        ra, rb = REPS[a], REPS[b]
        ok = np.isfinite(eff[ra]) & np.isfinite(eff[rb])
        c = pearsonr(eff[ra + "_mean"][ok], eff[rb + "_mean"][ok])[0]
        out["effect_corr"][f"{ra}-{rb}"] = float(c)
        print(f"effect map (mean paired diff) correlation {ra}-{rb}: {c:.3f}")
# effect vs separation
for r in REPS:
    m = eff[r + "_mean"]
    print(r, "mean paired soft-contact diff by separation band:",
          " ".join(f"[{lo},{hi}) {np.nanmean(m[(SEP >= lo) & (SEP < hi)]):+.4f}" for lo, hi in
                   ((2, 5), (5, 10), (10, 20), (20, 40), (40, 73))))

# domain classifier: which replicate (one vs rest), from soft contacts (mean-filled) and from Rg alone
Xall = np.concatenate([soft(R[r]["d"]) for r in REPS])
rep = np.concatenate([[i] * len(R[r]["d"]) for i, r in enumerate(REPS)])
Xall = np.where(np.isnan(Xall), np.nanmean(Xall, 0), Xall)
Z = StandardScaler().fit_transform(Xall)
gall = np.concatenate([rg(R[r]["d"]) for r in REPS])
out["domain_auc"] = {}
rng = np.random.default_rng(0)
perm = rng.permutation(len(Z))
tr, te = perm[: len(Z) // 2], perm[len(Z) // 2:]
for i, r in enumerate(REPS):
    clf = LogisticRegression(C=1e-3, max_iter=2000).fit(Z[tr], rep[tr] == i)
    a = roc_auc_score(rep[te] == i, clf.decision_function(Z[te]))
    a_rg = roc_auc_score(rep == i, gall)
    out["domain_auc"][r] = dict(contacts_lr=float(a), rg=float(a_rg))
    print(f"domain {r} vs rest: soft-contact LR AUC {a:.3f}, Rg alone AUC {a_rg:.3f}")

# transfer matrix: contact LR (C=1e-4, mean fill, train scaler) trained on replicate a, tested on b
out["transfer"] = {}
C = 1e-4
for a in REPS:
    Xa, ya, ma = soft(R[a]["d"]), R[a]["y"], R[a]["meta"]
    row = []
    for b in REPS:
        if a == b:
            pred = np.zeros(len(ya))
            for tr, te in GroupKFold(5).split(Xa, ya, ma.pair):
                mu = np.nan_to_num(np.nanmean(Xa[tr], 0), nan=0.5)
                f = lambda X: np.where(np.isnan(X), mu, X)
                sc = StandardScaler().fit(f(Xa[tr]))
                clf = LogisticRegression(C=C, max_iter=3000).fit(sc.transform(f(Xa[tr])), ya[tr])
                pred[te] = clf.decision_function(sc.transform(f(Xa[te])))
            auc = roc_auc_score(ya, pred)
        else:
            mu = np.nan_to_num(np.nanmean(Xa, 0), nan=0.5)
            f = lambda X: np.where(np.isnan(X), mu, X)
            sc = StandardScaler().fit(f(Xa))
            clf = LogisticRegression(C=C, max_iter=3000).fit(sc.transform(f(Xa)), ya)
            Xb = soft(R[b]["d"])
            auc = roc_auc_score(R[b]["y"], clf.decision_function(sc.transform(f(Xb))))
            # same, but the target replicate standardised with its own (label-free) statistics
            mub = np.nan_to_num(np.nanmean(Xb, 0), nan=0.5)
            Xb2 = np.where(np.isnan(Xb), mub, Xb)
            Za = (f(Xa) - f(Xa).mean(0)) / (f(Xa).std(0) + 1e-9)
            clf2 = LogisticRegression(C=C, max_iter=3000).fit(Za, ya)
            auc2 = roc_auc_score(R[b]["y"], clf2.decision_function((Xb2 - Xb2.mean(0)) / (Xb2.std(0) + 1e-9)))
            out["transfer"][f"{a}->{b}_selfstd"] = float(auc2)
        out["transfer"][f"{a}->{b}"] = float(auc)
        row.append(auc)
    print(f"train {a}: " + "  ".join(f"{b} {v:.3f}" for b, v in zip(REPS, row)) + "   (diag = 5-fold CV)")
for k, v in out["transfer"].items():
    if k.endswith("selfstd"):
        print(f"  {k}: {v:.3f}")
(HERE / "diag.json").write_text(json.dumps(out, indent=2))
