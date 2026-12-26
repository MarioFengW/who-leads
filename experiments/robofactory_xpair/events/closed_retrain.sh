#!/bin/bash
# Closed-loop matched comparison for retrained adapters (Claude, Dec 19).
# Usage: NAME=plain_t0.5 MODES="soft" CONDS="normal short late slow" bash closed_retrain.sh
# NAME is a folder in $L/event-adapter-retrain, or old / fix01. Cap 40 decisions: every success
# seen in earlier cap-100 runs finished within 16 decisions, failures were stuck for all 100.
set -eu
cd "$(dirname "$0")"
L=${L:-$HOME/rf_logs}
export RF_PY_BIN=${RF_PY_BIN:-$HOME/miniconda3/envs/robofactory/bin}; export PATH=$RF_PY_BIN:$PATH
export RF=${RF:-$HOME/RoboFactory_rx/robofactory}
export C0=LiftBarrier-rf_Agent0_150_seed100_ep150 C1=LiftBarrier-rf_Agent1_150_seed100_ep150 EP=150
case $NAME in
  old) A=$L/event-command-01/fit/best.pt;; fix01) A=$L/event-predictor-fix-01/best.pt;;
  *) A=$L/event-adapter-retrain/$NAME/best.pt;;
esac
export EVENT_ARM0=$A; unset EVENT_ARM1
export SEED0=${SEED0:-1000} SEED1=${SEED1:-1009} NPAR=${NPAR:-4} MAXSTEPS=${MAXSTEPS:-40} MODES=${MODES:-soft}
OUT=${OUT:-$L/event-adapter-retrain/closed}
for c in ${CONDS:-normal short late slow}; do
  case $c in
    normal) EXTRA="";; short) EXTRA="--late-agent=1 --late-sub=3";;
    late) EXTRA="--late-agent=1 --late-sub=6";; slow) EXTRA="--slow-agent=1 --slow-factor=0.5";;
  esac
  R=$OUT/$NAME/${c}_${SEED0}-${SEED1}_$(echo $MODES | tr ' ' '-')
  [[ -e $R ]] && { echo "skip $R"; continue; }
  echo "=== $NAME $c $(date)"; ROOT=$R EXTRA="$EXTRA" bash compare.sh
done
echo "=== done $NAME $(date)"
