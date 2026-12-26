#!/bin/bash
# Compat-guide pilot on original Lift Barrier policies: normal, late (6 sub-actions), slow (0.5), K=4, scenes 1000-1009
set -u
export RF=$HOME/RoboFactory_rx/robofactory PATH=$HOME/miniconda3/envs/robofactory/bin:$PATH
export RUN=$HOME/rf_logs/compat-lift-orig-01 CG_ARM0=$HOME/rf_logs/compat-lift-orig-01/arm0.pt
export EP=150 C0=LiftBarrier-rf_Agent0_150_seed100_ep150 C1=LiftBarrier-rf_Agent1_150_seed100_ep150
export CONFIG=configs/table/lift_barrier.yaml CG_K=4 NPAR=${NPAR:-2} SEED0=1000 SEED1=1009 MAXSTEPS=${MAXSTEPS:-250}
unset CG_ARM1
C=$(cd "$(dirname "$0")" && pwd)
for cond in ${CONDS:-normal late slow}; do
  case $cond in normal) EXTRA="";; late) EXTRA="--late-agent=1 --late-sub=6";; slow) EXTRA="--slow-agent=1 --slow-factor=0.5";; esac
  export ROOT=$RUN/$cond EXTRA
  echo "$(date) start $cond"
  bash $C/compare.sh && (cd $C && python summarize.py $ROOT) > $RUN/summary_$cond.txt 2>&1
  echo "$(date) done $cond"; cat $RUN/summary_$cond.txt
done
