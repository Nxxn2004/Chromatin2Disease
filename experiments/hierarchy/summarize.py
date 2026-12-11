"""Table of results.jsonl: train / val trace AUC per config and split seed (dev seeds 0-2), mean val over seeds 0-2.
Test AUC is deliberately not shown for development runs (selection uses val only); pass --final to show test
for the frozen final config."""
import json
import sys
from collections import defaultdict
from pathlib import Path

final = sys.argv[1] if len(sys.argv) > 1 and sys.argv[1] == "--final" else None
only = sys.argv[2] if final and len(sys.argv) > 2 else None
rows = defaultdict(dict)
for line in (Path(__file__).parent / "results.jsonl").read_text().splitlines():
    r = json.loads(line)
    rows[r["name"]][r["tag"]] = (r["train"]["trace_auc"], r["val"]["trace_auc"], r["test"]["trace_auc"],
                                 [i["best_epoch"] for i in r["infos"]], r["time"])
tags = ["s0", "s1", "s2"] + (["s3", "s4", "rep3"] if final else [])
print(f"{'config':24s} " + " ".join(f"{t:>14s}" for t in tags) + "   mean val s0-2 (n)   [train/val" +
      ("/test]" if final else "]"))
for name, d in sorted(rows.items(), key=lambda kv: -sum(kv[1][t][1] for t in tags[:3] if t in kv[1]) / max(1, sum(t in kv[1] for t in tags[:3]))):
    if only and name != only:
        continue
    f = (lambda v: f"{v[0]:.3f}/{v[1]:.4f}/{v[2]:.4f}") if final else (lambda v: f"{v[0]:.3f}/{v[1]:.4f}")
    cells = [f(d[t]) if t in d else "" for t in tags]
    vs = [d[t][1] for t in tags[:3] if t in d]
    print(f"{name:24s} " + " ".join(f"{c:>14s}" for c in cells) + (f"   {sum(vs) / len(vs):.4f} ({len(vs)})" if vs else ""))
