#!/bin/bash
# Time-step check: identical initial walkers (seed 21), t = 2, 20,000 walkers.
cd "$(dirname "$0")/.."
PY=.venv/bin/python
for cfg in "ula_x1 --euler --dt-factor 1" "mala_x1 --dt-factor 1" "mala_x4 --dt-factor 4" \
           "mala_x16 --dt-factor 16" "mala_x32 --dt-factor 32" "ula_x4 --euler --dt-factor 4"; do
  set -- $cfg; name=$1; shift
  $PY DecaAlanine/run.py dt_$name --start train --walkers 20000 --time 2 --seed 21 \
      --record 0.05 --snapshot-every 2 --snapshot-walkers 20000 --tracked 500 "$@" \
      > DecaAlanine/data/logs/dt_$name.log 2>&1
done
