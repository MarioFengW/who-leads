#!/bin/bash
# Chain after stage 1 so the box never idles waiting for a check-in (Dec 18 plan):
#  1. when the last stage-1 training ends: generate reactive Place Food / Stack Cube demos (beside the evals)
#  2. when stage-1 evals end: train Lift Barrier reactive (both arms) and run its normal eval
#  3. compatibility guide (codex/compatibility-dp code in ~/compat_xpair): fit for arm 0 on the reactive Lift
#     Barrier demos, then first / mean / guided at K=4 on scenes 1000-1009, normal / late / slow arm 1
# Stops there: stage 2 for the other tasks waits for S3an's go after the stage-1 numbers.
# Usage: source env.sh; nohup bash after_stage1.sh > ~/rf_logs/after_stage1.log 2>&1 &
V=$(cd $(dirname $0) && pwd); source $V/env.sh
until grep -q "TwoRobotsStackCube-rf trained" ~/rf_logs/stage1.log; do sleep 120; done
echo "$(date) stage-1 trainings done; generating reactive demos for Place Food and Stack Cube"
REACTIVE="PlaceFood:place_food TwoRobotsStackCube:two_robots_stack_cube" nohup bash $V/gen_all.sh > ~/rf_logs/gen_all3.log 2>&1 < /dev/null &
until grep -q "stage 1 done" ~/rf_logs/stage1.log; do sleep 120; done
echo "$(date) stage-1 evals done"
for T in PassShoe PlaceFood TwoRobotsStackCube; do
  echo "$T normal: $(cat ~/rf_logs/eval_stage1/$T/*.txt 2>/dev/null | awk '{s+=$1} END {print s"/"NR}')"
done
while pgrep -f "planner.run" >/dev/null; do sleep 60; done  # demo rendering and two trainings don't fit together
TASKS="LiftBarrier:lift_barrier" bash $V/stage2_reactive.sh
echo "$(date) Lift Barrier reactive trained"
# 3. compatibility guide
cd ~/compat_xpair/compat
export RUN=$HOME/rf_logs/compat-lift-01; mkdir -p $RUN
Z=$RF/data/zarr_data/LiftBarrierRx-rf
export CG_ARM0=$RUN/arm0.pt
[ -f $CG_ARM0 ] || python train.py "${Z}_Agent0_150.zarr" "${Z}_Agent1_150.zarr" "$CG_ARM0" \
  --ego 0 --device cuda --epochs 30 --batch 128 --seed 100 > "$RUN/fit.log" 2>&1
E=$(ls $RF/checkpoints | grep -o "LiftBarrierRx-rf_Agent0_150_seed100_ep[0-9]*" | head -1 | grep -o "[0-9]*$")
export EP=$E C0=LiftBarrierRx-rf_Agent0_150_seed100_ep$E C1=LiftBarrierRx-rf_Agent1_150_seed100_ep$E
export CONFIG=configs/table/lift_barrier.yaml CG_K=4 NPAR=${CG_NPAR:-4} SEED0=1000 SEED1=1009 MAXSTEPS=100
unset CG_ARM1
for job in "normal|" "late|--late-agent=1 --late-sub=6" "slow|--slow-agent=1 --slow-factor=0.5"; do
  export ROOT=$RUN/${job%%|*} EXTRA="${job#*|}"
  [ -d $ROOT ] || { bash compare.sh; python summarize.py $ROOT > $ROOT.summary.txt 2>&1; cat $ROOT.summary.txt; }
done
echo "$(date) after_stage1 done"
