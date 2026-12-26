#!/bin/bash
# closed-loop compare for event-command-01 (Claude, Dec 18)
cd "$(dirname "$0")"
export RF_PY_BIN=$HOME/miniconda3/envs/robofactory/bin PATH=$HOME/miniconda3/envs/robofactory/bin:$PATH
export RF=$HOME/RoboFactory_rx/robofactory RUN=$HOME/rf_logs/event-command-01
export C0=LiftBarrier-rf_Agent0_150_seed100_ep150 C1=LiftBarrier-rf_Agent1_150_seed100_ep150 EP=150
export EVENT_ARM0=$RUN/fit/best.pt; unset EVENT_ARM1
export SEED0=1000 SEED1=1009 NPAR=${NPAR:-4} MAXSTEPS=100 MODES=${MODES:-"base prior soft map multi"}
for c in $CONDS; do
  case $c in
    normal) EXTRA="";; short) EXTRA="--late-agent=1 --late-sub=3";;
    late) EXTRA="--late-agent=1 --late-sub=6";; slow) EXTRA="--slow-agent=1 --slow-factor=0.5";;
  esac
  echo "=== $c $(date)"; ROOT=$RUN/$c EXTRA="$EXTRA" bash compare.sh
done
echo "=== done $(date)"
