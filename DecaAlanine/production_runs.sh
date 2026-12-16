#!/bin/bash
# Production populations of the selected model (fine-tuned network + per-residue
# max-ent correction) from four starts, then the time-lagged (VAC) run.
cd "$(dirname "$0")/.."
PY=.venv/bin/python
W=DecaAlanine/data/ml/maxent_ftA/iteration10.pt
for s in uniform helix extended train; do
  $PY DecaAlanine/run.py prod_$s --start $s --walkers 25000 --time 40 --dt-factor 16 --seed 81 \
      --record 0.25 --snapshot-every 4 --snapshot-walkers 20000 --tracked 1000 --weights $W \
      > DecaAlanine/data/logs/prod_$s.log 2>&1
done
$PY DecaAlanine/vac_run.py prod_x2 --weights $W --start-file DecaAlanine/data/runs/prod_uniform.npz \
    --walkers 20000 --tracked 20000 --time 12 > DecaAlanine/data/logs/vac_prod_x2.log 2>&1
