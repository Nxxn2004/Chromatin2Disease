#!/bin/bash
# usage: experiments/pretrain/post.sh <config>   (run from anywhere)
# Paired-bootstrap comparison vs the contact LR for split seeds 0-4.
export OMP_NUM_THREADS=1
PY=/Users/worrawat/.miniconda3/envs/chromatin2disease/bin/python
cd "$(dirname "$0")/../.."
C=$1
for s in 0 1 2 3 4; do
  suf=$([ $s -eq 0 ] && echo "" || echo "_s$s")
  R=experiments/pretrain/runs/${C}_s$s
  [ -f $R/test_predictions.csv ] || { echo "seed $s: missing $R"; continue; }
  echo "== seed $s"
  echo -n "vs contact LR: "; $PY -m chromatin2disease.compare $R runs/baseline$suf:contact 2>/dev/null
done
