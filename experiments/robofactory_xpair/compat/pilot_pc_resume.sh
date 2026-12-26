#!/bin/bash
# Resume late/slow after Part 3 frees the PC: same env as run_eval.sh, skips finished seeds, no fresh-root mkdir
set -u
export RF=$HOME/RoboFactory_rx/robofactory PATH=$HOME/miniconda3/envs/robofactory/bin:$PATH
export RUN=$HOME/rf_logs/compat-lift-orig-01 CG_ARM0=$HOME/rf_logs/compat-lift-orig-01/arm0.pt
export EP=150 C0=LiftBarrier-rf_Agent0_150_seed100_ep150 C1=LiftBarrier-rf_Agent1_150_seed100_ep150
export CONFIG=configs/table/lift_barrier.yaml CG_K=4 NPAR=${NPAR:-6} SEED0=1000 SEED1=1009 MAXSTEPS=100
C=$(cd "$(dirname "$0")" && pwd)
export RF_EVAL_SCRIPT=$C/evaluate.py PYTHONPATH="$(dirname "$RF"):$RF/policy/Diffusion-Policy"
for cond in late slow; do
  case $cond in late) EXTRA="--late-agent=1 --late-sub=6";; slow) EXTRA="--slow-agent=1 --slow-factor=0.5";; esac
  export ROOT=$RUN/$cond EXTRA; mkdir -p $ROOT
  for mode in first mean guided; do export CG_MODE=$mode; bash $C/../eval_jobs.sh "$mode:$C0:$C1"; done
  (cd $C && python summarize.py $ROOT) > $RUN/summary_$cond.txt 2>&1; echo "$(date) done $cond"; cat $RUN/summary_$cond.txt
done
