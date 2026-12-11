#!/bin/bash
# Parallel job queue: bash pq.sh jobs.txt [workers=2]
# One job per line: "config|seed|hp-json|name|extra-args". Workers pull lines in order (mkdir lock).
# Worker 2+ only starts a job while the 1-minute load average is below 8 (shared 8-core laptop).
export OMP_NUM_THREADS=1
PY=/Users/worrawat/.miniconda3/envs/chromatin2disease/bin/python
cd "$(dirname "$0")"
JOBS="$1"; NW="${2:-2}"
STATE="logs/.pq_$(basename "$JOBS")"; echo 0 > "$STATE.idx"
grep -v '^\s*#' "$JOBS" | grep -v '^\s*$' > "$STATE.list"
TOTAL=$(wc -l < "$STATE.list")
next() {  # prints next line number or nothing
  while ! mkdir "$STATE.lock" 2>/dev/null; do sleep 0.2; done
  i=$(cat "$STATE.idx"); i=$((i + 1)); echo $i > "$STATE.idx"; rmdir "$STATE.lock"
  [ "$i" -le "$TOTAL" ] && echo $i
}
worker() {
  w=$1
  while true; do
    if [ "$w" -gt 1 ]; then  # stop if the queue is exhausted, else wait for a low load
      while [ "$(cat "$STATE.idx")" -lt "$TOTAL" ] && [ "$(sysctl -n vm.loadavg | awk '{print int($2)}')" -ge 8 ]; do sleep 60; done
    fi
    i=$(next); [ -z "$i" ] && break
    IFS='|' read -r cfg seed hp name extra <<< "$(sed -n "${i}p" "$STATE.list")"
    n=${name:-$cfg}; tag=s$seed; [[ "$extra" == *--rep* ]] && tag=rep3
    args=(--config "$cfg" --seed "$seed" --name "$n")
    [ -n "$hp" ] && args+=(--hp "$hp")
    [ -n "$extra" ] && args+=($extra)
    $PY run.py "${args[@]}" > "logs/${n}_${tag}.log" 2>&1
    grep RESULT "logs/${n}_${tag}.log" || echo "FAILED $n $tag"
  done
}
for w in $(seq 1 "$NW"); do worker "$w" & sleep 2; done
wait
echo DONE "$JOBS"
