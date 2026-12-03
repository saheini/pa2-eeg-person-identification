#!/bin/bash
# First results for the supervisor meeting: dataset, baseline and three quick model runs.
# Run in the terminal:  bash run_first_results.sh
set -e
cd "$(dirname "$0")"
PY=/opt/homebrew/bin/python3
DATA=data/lemon_30ch_1s.npz

# 1) Dataset: 30 channels, 1-s segments as in Cui et al., max. 150 segments per recording
[ -f "$DATA" ] || $PY data_prep.py --channels 30 --window 1 --max-seg 150 --out "$DATA"

# 2) Baseline on all four splits (takes only a few minutes)
$PY baseline.py --data "$DATA" --split all

# 3) Quick model runs: 60 subjects, reduced network, max. 20 epochs
QUICK="--max-subjects 60 --width 0.25 --epochs 20"
$PY train.py --data "$DATA" --split random --loss triplet $QUICK   # reproduction of Cui (random split)
$PY train.py --data "$DATA" --split ec2eo  --loss triplet $QUICK   # stricter split
$PY train.py --data "$DATA" --split random --loss ce      $QUICK   # cross-entropy comparison

# 4) Table with all results
$PY summarize.py --results results
