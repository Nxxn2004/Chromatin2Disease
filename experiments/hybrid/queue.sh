#!/bin/bash
# Run hybrid.py jobs from a file (one "<name> <seed> <args...>" per line), at most $2 (default 2) at a time.
#   bash experiments/hybrid/queue.sh jobs.txt 2
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1
PY=/Users/worrawat/.miniconda3/envs/chromatin2disease/bin/python
run() {
  set -- $1
  name=$1; seed=$2; shift 2
  $PY hybrid.py --name "$name" --seed "$seed" "$@" > "logs/${name}_s${seed}.log" 2>&1
  echo "finished $name s$seed: $(grep '^val\|^test' "logs/${name}_s${seed}.log" | tr '\n' ' ')"
}
export -f run
export PY
grep -v '^#' "$1" | grep -v '^$' | xargs -P "${2:-2}" -I{} bash -c 'run "{}"'
