#!/bin/bash
# Part 1b: cross-pairing on PassShoe (handover). Same protocol as LiftBarrier, but PassShoe has ~4x the
# frames per demo set (61k vs 15k), so 40 epochs here ~= the 35k gradient steps of 150 LiftBarrier epochs.
# Demos are ~4x longer than LiftBarrier (~400 sim steps), so the episode cap is 150 policy steps.
# Runs after split_demos.sh and jitter.sh free the GPU.
D=$(dirname $(readlink -f $0)); T=PassShoe-rf; E=40; CK=$HOME/RoboFactory/robofactory/checkpoints
sleep 120; while pgrep -f "^bash (run_ep150|split_demos|jitter)[.]sh" >/dev/null; do sleep 60; done
export EPOCHS=$E TASK=$T
for job in "0 100" "1 100" "0 200" "1 200"; do
  set -- $job
  [ -d $CK/${T}_Agent$1_150_seed$2_ep$E ] && continue
  bash $D/train_one.sh $1 $2 > $HOME/rf_logs/train_passshoe_a$1_s$2.log 2>&1 || { echo "FAILED $job"; exit 1; }
  echo "$(date) trained agent $1 seed $2"
done
c() { echo ${T}_Agent$1_150_seed$2_ep$E; }
echo "$(date) eval start"
CONFIG=configs/table/pass_shoe.yaml MAXSTEPS=150 NPAR=6 LP_NUM_THREADS=3 EP=$E ROOT=$HOME/rf_logs/eval_passshoe bash $D/eval_jobs.sh \
  AA:$(c 0 100):$(c 1 100) BB:$(c 0 200):$(c 1 200) AB:$(c 0 100):$(c 1 200) BA:$(c 0 200):$(c 1 100)
echo "$(date) eval done"
