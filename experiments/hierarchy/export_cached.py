"""Write runs/<name>_<tag>/ from a cached dev run (cache/preds/<name>_<tag>.npz, inits=1 -> raw logits), exactly what
run.py --save would have written for that run.   python export_cached.py pnb4_8 s0 s1 s2"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import data as D  # noqa: E402
from chromatin2disease.train import evaluate  # noqa: E402

KEYS_ORDER = ["label", "label_name", "replicate", "file", "trace_id", "trace", "pair", "n_nodes", "logit"]
name, tags = sys.argv[1], sys.argv[2:]
rows = [json.loads(l) for l in (HERE / "results.jsonl").read_text().splitlines()]
for tag in tags:
    rep = "rep3" if tag == "rep3" else None
    dat = D.load(0 if rep else int(tag[1:]), rep)
    z = np.load(HERE / "cache" / "preds" / f"{name}_{tag}.npz")
    assert sorted(z.files) == ["test_0", "train_0", "val_0"], z.files
    logits = {k: z[f"{k}_0"] for k in ("train", "val", "test")}
    metrics = {k: evaluate(dat[k]["meta"], logits[k]) for k in logits}
    rec = [r for r in rows if r["name"] == name and r["tag"] == tag][-1]
    for k in metrics:  # same numbers as the logged dev run
        assert abs(metrics[k]["trace_auc"] - rec[k]["trace_auc"]) < 1e-9, (k, metrics[k], rec[k])
    out = HERE / "runs" / f"{name}_{tag}"
    out.mkdir(parents=True, exist_ok=True)
    for k in ("val", "test"):
        meta = dat[k]["meta"].copy()
        meta["logit"] = logits[k]
        meta[KEYS_ORDER].to_csv(out / f"{k}_predictions.csv", index=False)
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    (out / "config.json").write_text(json.dumps(dict(rec["cfg"], seed=int(tag[1:]) if not rep else 0, rep=rep, name=name,
                                                     source="cache/preds (dev run)", best_epoch=rec["infos"][0]["best_epoch"]), indent=2))
    print(tag, {k: round(metrics[k]["trace_auc"], 4) for k in metrics})
