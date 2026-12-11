"""Table of results.jsonl (last record per name/seed): val / test trace AUC per seed, mean over seeds 0-2."""
import json
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
rec = {}
for line in open(HERE / "results.jsonl"):
    r = json.loads(line)
    rec[(r["name"], r["seed"])] = r
by = defaultdict(dict)
for (n, s), r in rec.items():
    by[n][s] = (r["metrics"]["val"]["trace_auc"], r["metrics"]["test"]["trace_auc"], r["metrics"]["train"]["trace_auc"])
print(f"{'name':22s} " + " ".join(f"{'s%d val/test' % s:>14s}" for s in range(5)) + "   mean012 val/test")
for n in sorted(by, key=lambda n: -sum(by[n].get(s, (0,))[0] for s in range(3))):
    cells = [f"{by[n][s][0]:.4f}/{by[n][s][1]:.4f}" if s in by[n] else " " * 13 for s in range(5)]
    m = [by[n][s] for s in range(3) if s in by[n]]
    mean = f"{sum(v for v, _, _ in m) / len(m):.4f}/{sum(t for _, t, _ in m) / len(m):.4f} (n={len(m)})" if m else ""
    print(f"{n:22s} " + " ".join(f"{c:>14s}" for c in cells) + "   " + mean)
