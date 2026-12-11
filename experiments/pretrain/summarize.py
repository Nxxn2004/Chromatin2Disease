"""Print results.jsonl as a table (last record per name/seed): train / val / test trace AUC, best epoch, minutes."""
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

rows = {}
for line in (Path(__file__).parent / "results.jsonl").read_text().splitlines():
    r = json.loads(line)
    rows[(r["name"], r["seed"])] = r
by = defaultdict(dict)
for (n, s), r in rows.items():
    by[n][s] = r
for n, d in by.items():
    cells = "  ".join(f"s{s}: {r['train_auc']:.3f}/{r['val_auc']:.3f}/{r['test_auc']:.3f} ep{r['best_epoch']} "
                      f"{r['minutes']:.0f}m" for s, r in sorted(d.items()))
    v012 = [d[s]["val_auc"] for s in (0, 1, 2) if s in d]
    t012 = [d[s]["test_auc"] for s in (0, 1, 2) if s in d]
    extra = f"  | mean val(0-2) {np.mean(v012):.3f} test {np.mean(t012):.3f} (n={len(v012)})" if len(v012) > 1 else ""
    print(f"{n:28s} {cells}{extra}")
