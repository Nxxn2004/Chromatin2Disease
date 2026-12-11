#!/bin/bash
# usage: bash chain.sh <seed>   -- trains frame2 inits 0,1,2 sequentially then combines (auditor re-run)
export OMP_NUM_THREADS=1
PY=/Users/worrawat/.miniconda3/envs/chromatin2disease/bin/python
V="$(cd "$(dirname "$0")" && pwd)"
s=$1
cd "$V/../../.."
for i in 0 1 2; do
  $PY "$V/vrun.py" run --config frame2 --seed $s --only-init $i > "$V/logs/frame2_init${i}_s$s.log" 2>&1
done
$PY "$V/vrun.py" combine --config frame2 --seed $s --k 3 > "$V/logs/combine_s$s.log" 2>&1
