#!/bin/bash
# Stage 1 on Vast: lockstep baselines for Pass Shoe, Place Food and Two-Robot Stack Cube.
# lockstep demos from gen_all.sh (run it first, in parallel) -> per-arm zarr -> both arms trained at once
# (fixed STEPS gradient steps, epochs computed from the data size) -> 50 normal episodes per task,
# evaluated in the background while the next task trains.
# Usage (on the box): source env.sh; nohup bash stage1_baselines.sh > ~/rf_logs/stage1.log 2>&1 &
D=$(cd $(dirname $0)/.. && pwd); source $(dirname $0)/env.sh
STEPS=${STEPS:-35000}; SEED=100
TASKS=${TASKS:-"PassShoe:pass_shoe PlaceFood:place_food TwoRobotsStackCube:two_robots_stack_cube"}
cd $RF
epochs_for() {  # gradient steps -> epochs for this zarr (98% train split, batch 64, drop_last)
  python - "$1" "$STEPS" <<'EOF'
import sys, zarr, math
n = zarr.open(sys.argv[1], 'r')['data/action'].shape[0]
per = int(0.98 * n) // 64
print(math.ceil(int(sys.argv[2]) / per))
EOF
}
maxsteps_for() {  # eval cap in policy steps: LiftBarrier (100-frame demos) used 100; scale with demo length
  python - "$1" <<'EOF'
import sys, zarr
e = zarr.open(sys.argv[1], 'r')['meta/episode_ends'][:]
print(max(100, int(0.4 * e[-1] / len(e)) + 40))
EOF
}
for TP in $TASKS; do
  T=${TP%%:*}; CFG=${TP##*:}; TASK=$T-rf
  while [ ! -f data/zarr_data/$TASK.ok ]; do sleep 60; done  # made by gen_all.sh
  E=$(epochs_for data/zarr_data/${TASK}_Agent0_150.zarr); MS=$(maxsteps_for data/zarr_data/${TASK}_Agent0_150.zarr)
  echo "$(date) $TASK: $E epochs for $STEPS steps, eval cap $MS policy steps"
  TP_PIDS=""
  for a in 0 1; do
    [ -d checkpoints/${TASK}_Agent${a}_150_seed${SEED}_ep$E ] && continue
    TASK=$TASK EPOCHS=$E RF=$RF bash $D/train_one.sh $a $SEED > ~/rf_logs/train_${T}_a$a.log 2>&1 &
    TP_PIDS="$TP_PIDS $!"; sleep 60  # stagger start-up (dataset load)
  done
  [ -n "$TP_PIDS" ] && wait $TP_PIDS
  echo "$(date) $TASK trained"
  if [ -f checkpoints/${TASK}_Agent0_150_seed${SEED}_ep$E/$E.ckpt ] && [ -f checkpoints/${TASK}_Agent1_150_seed${SEED}_ep$E/$E.ckpt ]; then
    # 80 GB disk: this task's training zarr is no longer needed (its h5 is kept and can be re-converted)
    rm -r -- "data/zarr_data/${TASK}_Agent0_150.zarr" "data/zarr_data/${TASK}_Agent1_150.zarr"
  else echo "$(date) $TASK training FAILED"; continue; fi
  C0=${TASK}_Agent0_150_seed${SEED}_ep$E; C1=${TASK}_Agent1_150_seed${SEED}_ep$E
  ( CONFIG=configs/table/$CFG.yaml MAXSTEPS=$MS NPAR=${NPAR:-6} MAXPAR=8 EP=$E SEED1=1049 \
      ROOT=$HOME/rf_logs/eval_stage1 RF=$RF bash $D/eval_jobs.sh $T:$C0:$C1 > ~/rf_logs/eval_stage1_$T.log 2>&1 ) &
done
wait
echo "$(date) stage 1 done"
for TP in $TASKS; do T=${TP%%:*}; tail -n 1 ~/rf_logs/eval_stage1_$T.log; done
