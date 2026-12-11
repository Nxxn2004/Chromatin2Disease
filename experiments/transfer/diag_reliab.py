"""Is the class effect different between replicates, or just noisier in the small ones?
Split-half reliability of the paired effect map (mean auxin - untreated soft contact per segment pair) within each
replicate, and the cross-replicate correlation corrected for that unreliability (disattenuated)."""
import json

import numpy as np

from common import HERE, REPS, SEP, load


def soft(d):
    return 1 / (1 + np.exp(-(238 - d) / 60))


rng = np.random.default_rng(0)
diffs = {}
for r in REPS:
    D = load(r)[0]["test"]
    order = D["meta"].sort_values(["pair", "label"]).index.to_numpy().reshape(-1, 2)
    s = soft(D["d"])
    diffs[r] = s[order[:, 1]] - s[order[:, 0]]
ok = np.all([(~np.isnan(v)).sum(0) >= 100 for v in diffs.values()], 0) & (SEP > 1)
maps, rel = {}, {}
for r, df in diffs.items():
    maps[r] = np.nanmean(df, 0)[ok]
    rs = []
    for _ in range(20):
        p = rng.permutation(len(df))
        a, b = np.nanmean(df[p[: len(p) // 2]], 0)[ok], np.nanmean(df[p[len(p) // 2:]], 0)[ok]
        h = np.corrcoef(a, b)[0, 1]
        rs.append(2 * h / (1 + h))  # Spearman-Brown: reliability of the full-replicate map
    rel[r] = float(np.mean(rs))
out = {"n_pairs_per_rep": {r: len(v) for r, v in diffs.items()}, "reliability": rel, "corr": {}, "disattenuated": {}}
for i, a in enumerate(REPS):
    for b in REPS[i + 1:]:
        c = float(np.corrcoef(maps[a], maps[b])[0, 1])
        out["corr"][f"{a}-{b}"] = c
        out["disattenuated"][f"{a}-{b}"] = c / np.sqrt(max(rel[a], 1e-3) * max(rel[b], 1e-3))
# effect size: mean |paired diff| relative to the noise
for r in REPS:
    out[f"{r}_map_rms"] = float(np.sqrt(np.mean(maps[r] ** 2)))
print(json.dumps(out, indent=2))
(HERE / "diag_reliability.json").write_text(json.dumps(out, indent=2))
