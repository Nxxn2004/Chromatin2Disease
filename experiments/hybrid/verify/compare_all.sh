#!/bin/bash
cd "$(dirname "$0")/../../.."
export OMP_NUM_THREADS=1
PY=/Users/worrawat/.miniconda3/envs/chromatin2disease/bin/python
cfg=${1:-runs/resid_sage_x5}; shift
for s in ${@:-0 1 2 3 4}; do
  suf=$([ $s = 0 ] && echo "" || echo "_s$s")
  me=experiments/hybrid/${cfg}_s$s
  echo "== seed $s ($me)"
  echo -n "vs contact LR: "; $PY -W ignore -m chromatin2disease.compare $me "runs/baseline${suf}:contact"
done
