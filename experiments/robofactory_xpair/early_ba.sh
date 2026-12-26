#!/bin/bash
# While arm 1 seed B trains, evaluate the crossed pair B0+A1 lightly (policy on CPU).
D=$(dirname $(readlink -f $0)); T=LiftBarrier-rf; E=150; CK=$HOME/RoboFactory/robofactory/checkpoints
until [ -f $CK/${T}_Agent0_150_seed200_ep$E/$E.ckpt ]; do sleep 60; done
echo "$(date) early BA start"
RF_POLICY_DEVICE=cpu OMP_NUM_THREADS=4 LP_NUM_THREADS=3 NPAR=2 EP=$E MAXSTEPS=100 setsid bash $D/eval_jobs.sh \
  BA:${T}_Agent0_150_seed200_ep$E:${T}_Agent1_150_seed100_ep$E &
P=$!
while pgrep -f "^bash train_all[.]sh" >/dev/null && kill -0 $P 2>/dev/null; do sleep 20; done
kill -- -$P 2>/dev/null; echo "$(date) early BA stopped"
