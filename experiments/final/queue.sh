#!/bin/bash
# Run one shell command per line of a jobs file (from the repo root), at most $2 (default 3) at a time.
#   bash experiments/final/queue.sh experiments/final/jobs.txt 3
cd "$(dirname "$0")/../.."
export OMP_NUM_THREADS=1
export PY=/Users/worrawat/.miniconda3/envs/chromatin2disease/bin/python
J=$(mktemp -d)
n=0
grep -v '^#' "$1" | grep -v '^$' | while IFS= read -r line; do n=$((n+1)); printf '%s\n' "$line" > "$J/$(printf %03d $n).sh"; done
ls "$J"/*.sh | xargs -P "${2:-3}" -n 1 bash
echo ALL_DONE
