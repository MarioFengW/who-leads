#!/bin/bash
# While seed B trains, evaluate A0+A1 lightly (2 episodes at a time, policy on CPU) for an early read.
# Stops itself when training ends; run_ep150.sh then continues all pairs (finished seeds are skipped).
D=$(dirname $(readlink -f $0)); T=LiftBarrier-rf; E=150; CK=$HOME/RoboFactory/robofactory/checkpoints
until [ -f $CK/${T}_Agent1_150_seed100_ep$E/$E.ckpt ]; do sleep 60; done
echo "$(date) early AA start"
RF_POLICY_DEVICE=cpu OMP_NUM_THREADS=4 LP_NUM_THREADS=3 NPAR=2 EP=$E MAXSTEPS=100 setsid bash $D/eval_jobs.sh \
  AA:${T}_Agent0_150_seed100_ep$E:${T}_Agent1_150_seed100_ep$E &
P=$!
while pgrep -f "^bash train_all[.]sh" >/dev/null && kill -0 $P 2>/dev/null; do sleep 20; done
kill -- -$P 2>/dev/null; echo "$(date) early AA stopped"
