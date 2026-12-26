#!/bin/bash
# Phase 1: as soon as both seed-A arms are trained, evaluate A0+A1 with the policy on CPU
#          (GPU memory is taken by training), while seed B trains.
# Phase 2: after all trainings, stop phase 1 and evaluate all four pairings (policy on GPU).
# Results: ~/rf_logs/eval_ep$EPOCHS/<pair>/<seed>.txt (1 = success).
D=$(dirname $(readlink -f $0)); T=LiftBarrier-rf; E=${EPOCHS:-50}
CK=$HOME/RoboFactory/robofactory/checkpoints
AA=AA:${T}_Agent0_150_seed100:${T}_Agent1_150_seed100
BB=BB:${T}_Agent0_150_seed200:${T}_Agent1_150_seed200
AB=AB:${T}_Agent0_150_seed100:${T}_Agent1_150_seed200
BA=BA:${T}_Agent0_150_seed200:${T}_Agent1_150_seed100
training() { pgrep -f "^bash train_all[.]sh" >/dev/null; }
while training && ! [ -f $CK/${T}_Agent1_150_seed100/$E.ckpt ]; do sleep 60; done
P1=
if training && [ -f $CK/${T}_Agent1_150_seed100/$E.ckpt ]; then
  echo "$(date) phase 1: AA eval on CPU policy"
  RF_POLICY_DEVICE=cpu NPAR=${NPAR1:-5} LP_NUM_THREADS=3 EP=$E setsid bash $D/eval_jobs.sh $AA > $HOME/rf_logs/eval_phase1.log 2>&1 &
  P1=$!
fi
while training; do sleep 60; done
[ -n "$P1" ] && { kill -- -$P1 2>/dev/null; sleep 5; echo "$(date) phase 1 stopped"; }
for a in 0 1; do for s in 100 200; do
  [ -f $CK/${T}_Agent${a}_150_seed$s/$E.ckpt ] || { echo "missing agent $a seed $s"; exit 1; }
done; done
echo "$(date) phase 2: all pairs"
NPAR=${NPAR:-8} LP_NUM_THREADS=3 EP=$E bash $D/eval_jobs.sh $AA $BB $AB $BA
echo "$(date) eval done"
