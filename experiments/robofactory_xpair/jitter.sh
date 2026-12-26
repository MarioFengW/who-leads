#!/bin/bash
# Part 3 (fix): train both arms on 150 regenerated Lift Barrier demos where one random arm starts its
# approach 0-50 env steps (0-2.5 s) late (RF_JITTER_MAX=50 in planner/solutions/lift_barrier.py).
# 120 epochs ~= 35k gradient steps, same as the 150-epoch runs on the original demos (episodes are longer).
# Then rerun the on-time eval and the delay test. Runs after split_demos.sh.
D=$(dirname $(readlink -f $0)); T=LiftBarrierJit-rf; E=120; CK=$HOME/RoboFactory/robofactory/checkpoints
while pgrep -f "^bash (run_ep150|split_demos)[.]sh" >/dev/null; do sleep 60; done
export EPOCHS=$E TASK=$T
for a in 0 1; do
  [ -d $CK/${T}_Agent${a}_150_seed100_ep$E ] && continue
  bash $D/train_one.sh $a 100 > $HOME/rf_logs/train_jitter_a$a.log 2>&1 || { echo "FAILED $a"; exit 1; }
  echo "$(date) trained jitter agent $a"
done
J0=${T}_Agent0_150_seed100_ep$E; J1=${T}_Agent1_150_seed100_ep$E
echo "$(date) eval start"
MAXSTEPS=100 NPAR=6 LP_NUM_THREADS=3 EP=$E ROOT=$HOME/rf_logs/eval_jitter bash $D/eval_jobs.sh J:$J0:$J1
for job in "JD1 1 1" "JD2 1 2" "JE1 0 1"; do set -- $job
  MAXSTEPS=100 NPAR=6 LP_NUM_THREADS=3 EP=$E SEED1=1049 EXTRA="--delay-agent $2 --delay-steps $3" \
    ROOT=$HOME/rf_logs/eval_jitter bash $D/eval_jobs.sh $1:$J0:$J1
done
echo "$(date) jitter done"
