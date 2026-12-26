#!/bin/bash
# Arrival-target closed loop, NORMAL condition only, on the PC after the command slow run finishes (meow2 does late+slow).
until grep -q "=== done" $HOME/rf_logs/event-command-01/closed.log; do sleep 60; done
cd "$(dirname "$0")"
export RF_PY_BIN=$HOME/miniconda3/envs/robofactory/bin PATH=$HOME/miniconda3/envs/robofactory/bin:$PATH
export RF=$HOME/RoboFactory_rx/robofactory RUN=$HOME/rf_logs/event-arrival-01
export C0=LiftBarrier-rf_Agent0_150_seed100_ep150 C1=LiftBarrier-rf_Agent1_150_seed100_ep150 EP=150
export EVENT_ARM0=$RUN/fit/best.pt; unset EVENT_ARM1
export SEED0=1000 SEED1=1009 NPAR=4 MAXSTEPS=100 MODES="base prior soft map multi"
echo "=== normal $(date)"; ROOT=$RUN/normal EXTRA="" bash compare.sh
echo "=== done $(date)"
