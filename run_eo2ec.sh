#!/bin/bash
# New experiment requested by the supervisor:
#   1) train on eyes open (EO), test on eyes closed (EC)  -> new training, 3 seeds
#   2) random split (EC + EO mixed) evaluated separately for EC-only and EO-only test segments
#      -> no new training, uses the saved models from run_full_v2.sh
#
# Start only AFTER run_full_v2.sh / run_full.sh has finished (both use the GPU):
#     caffeinate -i bash run_eo2ec.sh 2>&1 | tee -a run_eo2ec.log
#
# Estimate on a MacBook Air: ~1 h per network run -> ~6 h in total.
set -e
cd "$(dirname "$0")"
PY=/opt/homebrew/bin/python3
DATA=data/lemon_30ch_1s.npz
OUT=results_full
WIDTH=1.0
EPOCHS=40
SEEDS="1 2 3"
RUNS="eo2ec:triplet eo2ec:ce"

for SEED in $SEEDS; do
  for R in $RUNS; do
    SPLIT=${R%%:*}; LOSS=${R##*:}
    if [ -f "$OUT/${LOSS}_${SPLIT}_seed${SEED}/results.json" ]; then
      echo "skip ${LOSS} ${SPLIT} seed ${SEED} (already done)"
      continue
    fi
    echo "----- $(date '+%H:%M') ${LOSS} ${SPLIT} seed ${SEED} -----"
    $PY train.py --data "$DATA" --split "$SPLIT" --loss "$LOSS" --seed "$SEED" \
        --width "$WIDTH" --epochs "$EPOCHS" --out "$OUT"
  done
done

echo "----- $(date '+%H:%M') random split evaluated per condition -----"
$PY evaluate_by_condition.py --data "$DATA" --results "$OUT" --split random

$PY summarize.py --results "$OUT"
echo "===== $(date '+%H:%M') all done ====="
