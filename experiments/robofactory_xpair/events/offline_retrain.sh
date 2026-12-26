#!/bin/bash
# Paired wait/close + forced-event offline diagnostics for every adapter, 5 diffusion seeds.
set -eu
cd "$(dirname "$0")"
export RF=$HOME/RoboFactory/robofactory PATH=$HOME/miniconda3/envs/robofactory/bin:$PATH
export PYTHONPATH="$RF/policy/Diffusion-Policy:$(dirname $RF)"
CK=$RF/checkpoints/LiftBarrier-rf_Agent0_150_seed100_ep150/150.ckpt
L=$HOME/rf_logs
OUT=${OUT:-$L/event-adapter-retrain/offline}; mkdir -p $OUT
declare -A A=([old]=$L/event-command-01/fit/best.pt [fix01]=$L/event-predictor-fix-01/best.pt)
for d in $L/event-adapter-retrain/{plain,center}_t*/; do n=$(basename $d); [[ -f $d/checks.json ]] && A[$n]=$d/best.pt; done
for n in ${NAMES:-${!A[@]}}; do
  for s in 0 1 2 3 4; do
    f=$OUT/${n}_s$s.csv; [[ -e $f ]] && continue
    python offline.py "$CK" "${A[$n]}" "$f" --pairs --seed $s \
      --modes base prior soft map multi oracle force_none force_close 2>&1 | grep -v -i warn > $OUT/${n}_s$s.txt
  done
  echo "done $n"
done
