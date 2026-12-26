#!/bin/bash
# After the 150-epoch trainings finish, evaluate all four pairings at epoch 150.
# Episode cap: 100 policy steps (RoboFactory uses 250). Successful episodes finish in roughly
# 10-30 steps, and a failing episode at 250 steps takes ~20 min of GPU time, which would make
# 400 episodes take ~a day. The same cap applies to every pairing.
D=$(dirname $(readlink -f $0)); T=LiftBarrier-rf; E=150
while pgrep -f "^bash train_all[.]sh" >/dev/null; do sleep 60; done
for a in 0 1; do for s in 100 200; do
  [ -f $HOME/RoboFactory/robofactory/checkpoints/${T}_Agent${a}_150_seed${s}_ep$E/$E.ckpt ] || { echo "missing agent $a seed $s"; exit 1; }
done; done
echo "$(date) eval start"
c() { echo ${T}_Agent$1_150_seed$2_ep$E; }
MAXSTEPS=${MAXSTEPS:-100} NPAR=6 LP_NUM_THREADS=3 EP=$E bash $D/eval_jobs.sh \
  AA:$(c 0 100):$(c 1 100) BB:$(c 0 200):$(c 1 200) AB:$(c 0 100):$(c 1 200) BA:$(c 0 200):$(c 1 100)
echo "$(date) eval done"
