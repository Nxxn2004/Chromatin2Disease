#!/bin/bash
# Paired bootstrap vs the contact LR for one config on the given seeds.
#   bash experiments/hybrid/finalize.sh <config> [seeds...]      (default seeds 0 1 2 3 4; run from anywhere)
cd "$(dirname "$0")/../.."
export OMP_NUM_THREADS=1
PY=/Users/worrawat/.miniconda3/envs/chromatin2disease/bin/python
cfg=$1; shift
seeds=${@:-0 1 2 3 4}
for s in $seeds; do
  suf=$([ $s = 0 ] && echo "" || echo "_s$s")
  me=experiments/hybrid/runs/${cfg}_s$s
  echo "== seed $s"
  echo -n "vs contact LR: "; $PY -W ignore -m chromatin2disease.compare $me runs/baseline$suf:contact
done
