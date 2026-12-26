#!/bin/bash
# Generate every demo set on the box (CPU work, overlaps with GPU training):
#   lockstep:  <Task>-rf    (RF_REACTIVE unset; same planner as the official datasets)
#   reactive:  <Task>Rx-rf  (RF_REACTIVE=1)
# then convert to per-arm zarr (150 demos) and touch data/zarr_data/<name>.ok when ready.
# Usage: source env.sh; nohup bash gen_all.sh > ~/rf_logs/gen_all.log 2>&1 &
D=$(cd $(dirname $0)/.. && pwd); source $(dirname $0)/env.sh
NPROC=${NPROC:-10}
LOCKSTEP=${LOCKSTEP:-"PassShoe:pass_shoe PlaceFood:place_food TwoRobotsStackCube:two_robots_stack_cube"}
REACTIVE=${REACTIVE:-"LiftBarrier:lift_barrier PassShoe:pass_shoe PlaceFood:place_food TwoRobotsStackCube:two_robots_stack_cube"}
cd $RF
gen() {  # gen <Task> <cfg> <name> <reactive 0|1>
  T=$1; CFG=$2; NAME=$3
  [ -f data/zarr_data/$NAME.ok ] && return
  if [ ! -f data/h5_data/$NAME.h5 ]; then
    ok=0
    for try in 1 2 3 4 5 6 7 8 9 10; do
      # rendering needs ~3-4 GB of GPU memory; wait while two trainings fill the card
      while [ $(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1) -lt 4500 ]; do sleep 120; done
      echo "$(date) generating $NAME (try $try)"
      RF_REACTIVE=$4 RF_MAX_EP_STEPS=1500 python -m robofactory.planner.run -c configs/table/$CFG.yaml -o=rgb \
        --render-mode=sensors -b=cpu -n 150 --only-count-success --num-procs $NPROC \
        --record-dir demos_$NAME --traj-name d > ~/rf_logs/gen_$NAME.log 2>&1 && { ok=1; break; }
      echo "$(date) gen failed $NAME, retrying"; sleep 300
    done
    [ $ok = 1 ] || { echo "gen FAILED $NAME"; return; }
    ln -sf $PWD/demos_$NAME/$T-rf/motionplanning/d.h5 data/h5_data/$NAME.h5
    ln -sf $PWD/demos_$NAME/$T-rf/motionplanning/d.json data/h5_data/$NAME.json
  fi
  # the 80 GB disk is the bottleneck: wait for room (a 150-demo zarr pair is 5-15 GB). 75-demo runs reuse
  # the 150 zarr through task.dataset.max_train_episodes instead of a second copy.
  while [ $(df --output=avail -BG / | tail -1 | tr -dc 0-9) -lt ${MIN_FREE_GB:-18} ]; do sleep 120; done
  python $D/h5_to_zarr_stream.py $NAME 150 2 > /dev/null || { echo "zarr FAILED $NAME"; return; }
  touch data/zarr_data/$NAME.ok; echo "$(date) ready $NAME"
}
for TP in $LOCKSTEP; do gen ${TP%%:*} ${TP##*:} ${TP%%:*}-rf 0; done
for TP in $REACTIVE; do gen ${TP%%:*} ${TP##*:} ${TP%%:*}Rx-rf 1; done
echo "$(date) all demos done"
