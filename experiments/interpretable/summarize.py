"""Table of the interpretable-model re-implementation per split, plus paired-bootstrap comparisons with our runs in runs/.

    python experiments/interpretable/summarize.py [--tag TAG]

Prints a markdown table and writes experiments/interpretable/results.json (and compare.txt with the raw compare output).
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SPLITS = ["s0", "s1", "s2", "s3", "s4", "rep1", "rep2", "rep3"]
OURS = ["baseline:contact"]  # the GNN comparisons (hier, 5-GNN ensemble) are in experiments/final/vs_interpretable.py


def ours_dir(model, split):
    run, _, col = model.partition(":")
    suffix = "" if split == "s0" else f"_{split}"
    d = ROOT / "runs" / f"{run}{suffix}"
    return d, (f"{d.relative_to(ROOT)}:{col}" if col else str(d.relative_to(ROOT)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    rows, comps, raw = [], {}, []
    print("| split | val trace | test trace | test bag10 AUC (correct) | test bag50 AUC (correct) | "
          "bag10 / bag50 correct at val cutoff | best epochs |")
    print("|---|---|---|---|---|---|---|")
    for s in SPLITS:
        name = f"interp_{s}" + (f"_{args.tag}" if args.tag else "")
        d = HERE / "runs" / name
        if not (d / "cutoff.json").exists():
            continue
        m = json.loads((d / "metrics.json").read_text())
        cut = json.loads((d / "cutoff.json").read_text())
        eps = [r["best_epoch"] for r in json.loads((d / "per_init.json").read_text())]
        t, v = m["test"], m["val"]
        rows.append(dict(split=s, val_trace=v["trace_auc"], test=t, cutoff=cut, best_epochs=eps))
        print(f"| {s} | {v['trace_auc']:.3f} | {t['trace_auc']:.3f} | {t['bag10_auc']:.3f} "
              f"({t['bag10_correct']}/{t['bag10_total']}) | {t['bag50_auc']:.3f} ({t['bag50_correct']}/{t['bag50_total']}) | "
              f"{cut['test_bag10_correct_at_cutoff']} / {cut['test_bag50_correct_at_cutoff']} (cut {cut['cutoff']:+.2f}) | "
              f"{eps} |")
        for model in OURS:
            od, member = ours_dir(model, s)
            if not (od / "test_predictions.csv").exists():
                continue
            cmd = [sys.executable, "-m", "chromatin2disease.compare", str(d.relative_to(ROOT)), member]
            out = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
            line = (out.stdout.strip().splitlines() or [out.stderr.strip()[-300:]])[-1]
            raw.append(f"{s} {model}: {' '.join(cmd[1:])}\n  {line}")
            om = json.loads((od / "metrics.json").read_text())
            run, _, col = model.partition(":")
            ot = (om[col] if col else om)["test"]
            line += (f"  | B test bag10 {ot['bag10_auc']:.3f} ({ot['bag10_correct']}/{ot['bag10_total']})"
                     f" bag50 {ot['bag50_auc']:.3f} ({ot['bag50_correct']}/{ot['bag50_total']})")
            comps.setdefault(s, {})[model] = line
    print()
    for s, c in comps.items():
        for model, line in c.items():
            print(f"{s:5s} interp vs {model:17s} {line}")
    (HERE / ("results" + (f"_{args.tag}" if args.tag else "") + ".json")).write_text(
        json.dumps(dict(rows=rows, compare=comps), indent=2))
    (HERE / ("compare" + (f"_{args.tag}" if args.tag else "") + ".txt")).write_text("\n".join(raw) + "\n")


if __name__ == "__main__":
    main()
