#!/bin/bash
# run jobs (one "config seed [hp-json] [name] [extra]" per line) sequentially; usage: bash queue.sh jobs.txt
export OMP_NUM_THREADS=1
PY=/Users/worrawat/.miniconda3/envs/chromatin2disease/bin/python
cd "$(dirname "$0")"
while IFS='|' read -r cfg seed hp name extra; do
  [ -z "$cfg" ] && continue
  case "$cfg" in \#*) continue;; esac
  n=${name:-$cfg}
  args=(--config "$cfg" --seed "$seed" --name "$n")
  [ -n "$hp" ] && args+=(--hp "$hp")
  [ -n "$extra" ] && args+=($extra)
  $PY run.py "${args[@]}" > "logs/${n}_s${seed}${extra:+_x}.log" 2>&1
  grep RESULT "logs/${n}_s${seed}${extra:+_x}.log"
done < "$1"
