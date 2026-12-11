#!/bin/bash
# Runs every benchmark split one after another (one training process at a time); skips finished splits.
cd "$(dirname "$0")/../.."
export OMP_NUM_THREADS=1
PY=/Users/worrawat/.miniconda3/envs/chromatin2disease/bin/python
for s in ${SPLITS:-s0 s1 s2 rep3 s3 s4 rep1 rep2}; do
  [ -f experiments/interpretable/runs/interp_$s${TAG:+_$TAG}/cutoff.json ] && continue
  rm -f experiments/interpretable/logs/interp_$s${TAG:+_$TAG}.log
  $PY experiments/interpretable/run.py --split $s ${TAG:+--tag $TAG} ${STOP:+--stop $STOP} ${DEVICE:+--device $DEVICE} 2>&1 | grep -v -i warn
done
