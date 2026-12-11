#!/bin/bash
# usage: queue.sh jobfile  -- runs each line (args to finetune.py or "PT <args to pretrain.py>") sequentially
export OMP_NUM_THREADS=1
PY=/Users/worrawat/.miniconda3/envs/chromatin2disease/bin/python
cd "$(dirname "$0")"
while IFS= read -r line; do
  [ -z "$line" ] && continue
  tag=$(echo "$line" | tr ' /.' '___' | tr -s '_' | cut -c1-90)
  if [[ "$line" == PT* ]]; then $PY pretrain.py ${line#PT } > logs/pt_$tag.log 2>&1
  else $PY finetune.py $line > logs/ft_$tag.log 2>&1; fi
done < "$1"
