#!/bin/bash
# Full experiment: all subjects, full Cui network, several seeds.
#
# Start in the terminal (Mac plugged in; 'caffeinate' prevents sleep):
#     caffeinate -i bash run_full.sh 2>&1 | tee -a run_full.log
#
# - Runs everything for seed 1 first, then seed 2, then seed 3.
# - Finished runs are skipped, so the script can simply be restarted (e.g. the next night).
# - Rough estimate on a MacBook Air: ~1 h per network run, ~6 h per seed.
set -e
cd "$(dirname "$0")"
PY=/opt/homebrew/bin/python3
DATA=data/lemon_30ch_1s.npz
OUT=results_full
WIDTH=1.0          # 1.0 = full network as in Cui et al.; 0.25 = 4x smaller, ~3x faster
EPOCHS=40
SEEDS="1 2 3"
# Runs per seed, most important first: "split loss"
RUNS="openset:triplet openset:ce ec2eo:triplet ec2eo:ce random:triplet random:ce"

[ -f "$DATA" ] || $PY data_prep.py --channels 30 --window 1 --max-seg 150 --out "$DATA"

for SEED in $SEEDS; do
  echo "===== $(date '+%H:%M') seed $SEED ====="
  if [ ! -f "$OUT/baseline_openset_seed$SEED/results.json" ]; then
    $PY baseline.py --data "$DATA" --split all --seed "$SEED" --out "$OUT"
  fi
  for R in $RUNS; do
    SPLIT=${R%%:*}; LOSS=${R##*:}
    if [ -f "$OUT/${LOSS}_${SPLIT}_seed${SEED}/results.json" ]; then
      echo "skip ${LOSS} ${SPLIT} seed ${SEED} (already done)"
      continue
    fi
    echo "----- $(date '+%H:%M') ${LOSS} ${SPLIT} seed ${SEED} -----"
    $PY train.py --data "$DATA" --split "$SPLIT" --loss "$LOSS" --seed "$SEED" \
        --width "$WIDTH" --epochs "$EPOCHS" --out "$OUT"
    $PY summarize.py --results "$OUT" > /dev/null   # keep the table up to date
  done
done

$PY summarize.py --results "$OUT"
echo "===== $(date '+%H:%M') all done ====="
