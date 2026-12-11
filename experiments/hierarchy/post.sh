#!/bin/bash
# Paired-bootstrap comparison with the contact LR and the 3-member ensemble (contact LR + this run + pair) for the frozen final config: bash post.sh <config-run-name>
# Writes logs/post_<name>.txt. Run from anywhere (cds to the repo root).
export OMP_NUM_THREADS=1
PY=/Users/worrawat/.miniconda3/envs/chromatin2disease/bin/python
NAME="$1"
cd "$(dirname "$0")/../.."
H=experiments/hierarchy
OUT=$H/logs/post_${NAME}.txt
: > "$OUT"
for t in s0 s1 s2 s3 s4 rep3; do
  suf="_$t"; [ "$t" = s0 ] && suf=""
  mine=$H/runs/${NAME}_$t
  [ -d "$mine" ] || { echo "missing $mine" >> "$OUT"; continue; }
  {
    echo "=== $t"
    echo "--- vs baseline$suf:contact"; $PY -m chromatin2disease.compare "$mine" runs/baseline$suf:contact 2>/dev/null
    echo "--- ens3h"; $PY -m chromatin2disease.ensemble runs/baseline$suf:contact "$mine" runs/pair$suf \
      --out $H/ens/ens3h_$t 2>/dev/null
  } >> "$OUT"
done
cat "$OUT"
