#!/bin/bash
# Adapter-only retraining on the corrected predictor: teacher 0 / 0.5 / 1, plain and centered.
set -eu
cd "$(dirname "$0")"
export RF=$HOME/RoboFactory/robofactory PATH=$HOME/miniconda3/envs/robofactory/bin:$PATH
export PYTHONPATH="$RF/policy/Diffusion-Policy:$(dirname $RF)"
P=$HOME/rf_logs/event-predictor-fix-01/best.pt
OUT=${OUT:-$HOME/rf_logs/event-adapter-retrain}
for c in ${CENTERS:-plain center}; do
  for t in ${TEACHERS:-0 0.5 1}; do
    d=$OUT/${c}_t$t; [[ -e $d/checks.json ]] && continue
    flag=""; [[ $c == center ]] && flag=--center
    echo "=== $d $(date)"
    python retrain_adapter.py "$P" "$d" --teacher $t $flag --epochs ${EPOCHS:-20} 2>&1 | grep -v -i warn | tee "$d.jsonl"
  done
done
echo "=== done $(date)"
