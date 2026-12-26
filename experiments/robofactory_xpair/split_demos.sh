#!/bin/bash
# Part 2: do the arms need to see the same demos? Each arm is trained (seed 100, 150 epochs) on
# demos 0-74 (h1) or 75-149 (h2). Matched pairs: h1+h1, h2+h2. Split pairs: h1+h2, h2+h1.
# Runs after the cross-pairing eval (run_ep150.sh) frees the GPU.
D=$(dirname $(readlink -f $0)); T=LiftBarrier-rf; E=150; CK=$HOME/RoboFactory/robofactory/checkpoints
while pgrep -f "^bash run_ep150[.]sh" >/dev/null; do sleep 60; done
export EPOCHS=$E
for job in "0 h1" "1 h1" "0 h2" "1 h2"; do
  set -- $job
  [ -d $CK/${T}_Agent$1_$2_seed100_ep$E ] && continue
  N=$2 bash $D/train_one.sh $1 100 > $HOME/rf_logs/train_split_a$1_$2.log 2>&1 || { echo "FAILED $job"; exit 1; }
  echo "$(date) trained agent $1 on $2"
done
c() { echo ${T}_Agent$1_$2_seed100_ep$E; }
echo "$(date) eval start"
MAXSTEPS=100 NPAR=6 LP_NUM_THREADS=3 EP=$E ROOT=$HOME/rf_logs/eval_split bash $D/eval_jobs.sh \
  H11:$(c 0 h1):$(c 1 h1) H22:$(c 0 h2):$(c 1 h2) H12:$(c 0 h1):$(c 1 h2) H21:$(c 0 h2):$(c 1 h1)
echo "$(date) eval done"
