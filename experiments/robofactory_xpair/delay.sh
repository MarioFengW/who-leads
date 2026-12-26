#!/bin/bash
# Delayed partner on LiftBarrier: arm 1 holds still for k policy steps at the start (k = 1, 2, 3, 5),
# paired with its own training partner (A0+A1, 150 epochs). Seeds 1000-1049. Eval-only, policy on CPU
# so it can run next to the split-demo training. Compare with A0+A1 without delay (75/100).
D=$(dirname $(readlink -f $0)); T=LiftBarrier-rf; E=150
while pgrep -f "^bash run_ep150[.]sh" >/dev/null; do sleep 60; done
A0=${T}_Agent0_150_seed100_ep$E; A1=${T}_Agent1_150_seed100_ep$E
for k in 1 2 3 5; do
  RF_POLICY_DEVICE=cpu OMP_NUM_THREADS=4 LP_NUM_THREADS=3 NPAR=2 EP=$E MAXSTEPS=100 SEED1=1049 \
    EXTRA="--delay-agent 1 --delay-steps $k" ROOT=$HOME/rf_logs/eval_delay bash $D/eval_jobs.sh D$k:$A0:$A1
done
echo "$(date) delay done"
