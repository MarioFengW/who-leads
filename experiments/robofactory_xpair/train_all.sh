#!/bin/bash
# Seed A = 100 (RoboFactory README example seed), seed B = 200. One run at a time (GPU memory).
D=$(dirname $(readlink -f $0))
export EPOCHS=${EPOCHS:-150}  # RoboFactory default is 300 (it also saves at 150)
for job in "0 100" "1 100" "0 200" "1 200"; do
  set -- $job
  [ -d $HOME/RoboFactory/robofactory/checkpoints/LiftBarrier-rf_Agent$1_150_seed$2_ep$EPOCHS ] && continue
  bash $D/train_one.sh $1 $2 > $HOME/rf_logs/train_a$1_s$2_ep$EPOCHS.log 2>&1 || { echo "FAILED $job"; exit 1; }
  echo "$(date) finished agent $1 seed $2"
done
