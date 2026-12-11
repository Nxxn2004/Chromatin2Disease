#!/bin/bash
# usage: bash experiments/geometry/queue.sh "config:seed[:inits]" ...   (runs sequentially, one log per run in logs/)
export OMP_NUM_THREADS=1
PY=/Users/worrawat/.miniconda3/envs/chromatin2disease/bin/python
D="$(cd "$(dirname "$0")" && pwd)"
for item in "$@"; do
  IFS=: read -r cfg seed inits <<< "$item"
  extra=""; [ -n "$inits" ] && extra="--inits $inits"
  $PY "$D/run.py" --config "$cfg" --seed "$seed" $extra > "$D/logs/${cfg}${inits:+_i$inits}_s${seed}.log" 2>&1
done
