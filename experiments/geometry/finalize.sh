#!/bin/bash
# usage (from the repo root): bash experiments/geometry/finalize.sh <run tag, e.g. frame2_i3>
# For split seeds 0-4: paired bootstrap of test AUC vs runs/baseline*:contact. Output: experiments/geometry/final_<tag>.txt
export OMP_NUM_THREADS=1
PY=/Users/worrawat/.miniconda3/envs/chromatin2disease/bin/python
TAG=$1
OUT=experiments/geometry/final_${TAG}.txt
: > "$OUT"
for s in 0 1 2 3 4; do
  suf="_s$s"; [ $s = 0 ] && suf=""
  R=experiments/geometry/runs/${TAG}_s$s
  echo "== seed $s" >> "$OUT"
  echo -n "vs contact LR:  " >> "$OUT"; $PY -m chromatin2disease.compare $R runs/baseline$suf:contact 2>/dev/null >> "$OUT"
done
cat "$OUT"
