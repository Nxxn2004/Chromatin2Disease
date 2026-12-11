#!/bin/bash
# Auditor: recompute the paired bootstrap vs the contact LR for a run prefix.
export OMP_NUM_THREADS=1
PY=/Users/worrawat/.miniconda3/envs/chromatin2disease/bin/python
cd "$(dirname "$0")/../../.."
P=$1; SEEDS=${2:-"0 1 2 3 4"}
for s in $SEEDS; do
  suf=$([ $s -eq 0 ] && echo "" || echo "_s$s")
  R=${P}_s$s
  echo "== seed $s ($R)"
  echo -n "vs contact LR: "; $PY -m chromatin2disease.compare $R runs/baseline${suf}:contact 2>/dev/null
done
