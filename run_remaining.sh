#!/bin/bash
# All remaining long runs in one script (state 12.11.2026):
#
#   A) 2 x 2 design: train and test on the SAME condition
#        ec2ec = only eyes closed, eo2eo = only eyes open (random 80/10/10 within the condition)
#        triplet + cross-entropy + bandpower baseline, seeds 1-3
#   B) Network WITHOUT LSTM (supervisor's idea, 12.11.): CNN -> attention -> FC
#        triplet, splits openset and ec2eo, seeds 1-3
#        compared with the full network (already trained)
#
# Order: everything for seed 1 first, then seed 2, then seed 3, so usable results exist early.
# Finished runs are skipped: if the Mac stops, simply start the script again.
#
# Start in the terminal (Mac plugged in; 'caffeinate' prevents sleep):
#     caffeinate -i bash run_remaining.sh 2>&1 | tee -a run_remaining.log
#
# Estimate on a MacBook Air: ~1 h per run with LSTM, probably less without
# -> about 15-18 h in total.
set -e
cd "$(dirname "$0")"
PY=/opt/homebrew/bin/python3
DATA=data/lemon_30ch_1s.npz
OUT=results_full
WIDTH=1.0
EPOCHS=40
SEEDS="1 2 3"
RUNS_SAME="ec2ec:triplet eo2eo:triplet ec2ec:ce eo2eo:ce"
RUNS_NOLSTM="openset:triplet ec2eo:triplet"

for SEED in $SEEDS; do
  echo "===== $(date '+%H:%M') seed $SEED ====="

  # A) baseline (a few minutes)
  for SPLIT in ec2ec eo2eo; do
    if [ ! -f "$OUT/baseline_${SPLIT}_seed${SEED}/results.json" ]; then
      $PY baseline.py --data "$DATA" --split "$SPLIT" --seed "$SEED" --out "$OUT"
    fi
  done

  # A) networks, same condition
  for R in $RUNS_SAME; do
    SPLIT=${R%%:*}; LOSS=${R##*:}
    if [ -f "$OUT/${LOSS}_${SPLIT}_seed${SEED}/results.json" ]; then
      echo "skip ${LOSS} ${SPLIT} seed ${SEED} (already done)"; continue
    fi
    echo "----- $(date '+%H:%M') ${LOSS} ${SPLIT} seed ${SEED} -----"
    $PY train.py --data "$DATA" --split "$SPLIT" --loss "$LOSS" --seed "$SEED" \
        --width "$WIDTH" --epochs "$EPOCHS" --out "$OUT"
    $PY summarize.py --results "$OUT" > /dev/null
  done

  # B) without LSTM
  for R in $RUNS_NOLSTM; do
    SPLIT=${R%%:*}; LOSS=${R##*:}
    if [ -f "$OUT/${LOSS}_${SPLIT}_nolstm_seed${SEED}/results.json" ]; then
      echo "skip ${LOSS} ${SPLIT} without LSTM seed ${SEED} (already done)"; continue
    fi
    echo "----- $(date '+%H:%M') ${LOSS} ${SPLIT} WITHOUT LSTM seed ${SEED} -----"
    $PY train.py --data "$DATA" --split "$SPLIT" --loss "$LOSS" --seed "$SEED" \
        --width "$WIDTH" --epochs "$EPOCHS" --out "$OUT" --no-lstm
    $PY summarize.py --results "$OUT" > /dev/null
  done
done

$PY summarize.py --results "$OUT"
echo "===== $(date '+%H:%M') all done ====="
