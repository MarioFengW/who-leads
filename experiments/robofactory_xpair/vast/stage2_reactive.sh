#!/bin/bash
# Stage 2 on Vast: reactive partner demos (RF_REACTIVE=1, see planner/reactive.py) for the tasks that
# passed stage 1, then train both arms with the same STEPS as the baselines and run the normal eval.
# Usage: source env.sh; TASKS="LiftBarrier:lift_barrier PassShoe:pass_shoe" nohup bash stage2_reactive.sh > ~/rf_logs/stage2.log 2>&1 &
# Extra knobs: VAR=Rx (name suffix), AUX=1 (adds the partner-prediction head; reuses the Rx demos),
#              N=150|75 (demo count; 75 = first 75 of the same Rx demos).
D=$(cd $(dirname $0)/.. && pwd); source $(dirname $0)/env.sh
STEPS=${STEPS:-35000}; SEED=100; N=${N:-150}; NPROC=${NPROC:-10}  # must divide 150 (run.py gives each process 150/NPROC demos)
TASKS=${TASKS:-"LiftBarrier:lift_barrier"}
VAR=Rx; [ -n "$AUX" ] && VAR=RxAux
cd $RF
epochs_for() { python - "$1" "$STEPS" <<'EOF'
import sys, zarr, math
n = zarr.open(sys.argv[1], 'r')['data/action'].shape[0]
print(math.ceil(int(sys.argv[2]) / (int(0.98 * n) // 64)))
EOF
}
maxsteps_for() { python - "$1" <<'EOF'
import sys, zarr
e = zarr.open(sys.argv[1], 'r')['meta/episode_ends'][:]
print(max(100, int(0.4 * e[-1] / len(e)) + 40))
EOF
}
for TP in $TASKS; do
  T=${TP%%:*}; CFG=${TP##*:}; RX=${T}Rx-rf
  while [ ! -f data/zarr_data/$RX.ok ]; do sleep 60; done  # made by gen_all.sh
  # 2. train both arms
  Z=${T}${VAR}-rf
  for a in 0 1; do [ -e data/zarr_data/${Z}_Agent${a}_150.zarr ] || ln -s $PWD/data/zarr_data/${RX}_Agent${a}_150.zarr data/zarr_data/${Z}_Agent${a}_150.zarr; done
  E=$(epochs_for data/zarr_data/${Z}_Agent0_150.zarr); MS=$(maxsteps_for data/zarr_data/${RX}_Agent0_150.zarr)
  XH=""; [ -n "$AUX" ] && XH="+policy.aux_weight=${AUX_W:-0.5} +task.dataset.aux_key=partner_future"
  # 75 demos = the 150 zarr with training capped at 75 episodes (same STEPS, so more epochs over less data)
  [ "$N" != 150 ] && { XH="$XH task.dataset.max_train_episodes=$N"; E=$(( (E * 150 + N - 1) / N )); }
  echo "$(date) $Z N=$N: $E epochs for $STEPS steps, eval cap $MS"
  P=""
  for a in 0 1; do
    [ -d checkpoints/${Z}_Agent${a}_${N}_seed${SEED}_ep$E ] && continue
    TASK=$T-rf ZARR=$Z N=150 OUT=${Z}_Agent${a}_${N}_seed${SEED}_ep$E EPOCHS=$E EXTRA_HYDRA="$XH" RF=$RF bash $D/train_one.sh $a $SEED > ~/rf_logs/train_${Z}_${N}_a$a.log 2>&1 &
    P="$P $!"; sleep 60
  done
  [ -n "$P" ] && wait $P
  echo "$(date) $Z trained"
  C0=${Z}_Agent0_${N}_seed${SEED}_ep$E; C1=${Z}_Agent1_${N}_seed${SEED}_ep$E
  ( CONFIG=configs/table/$CFG.yaml MAXSTEPS=$MS NPAR=${NPAR:-6} MAXPAR=8 EP=$E SEED1=1049 \
      ROOT=$HOME/rf_logs/eval_stage2 RF=$RF bash $D/eval_jobs.sh ${Z}_$N:$C0:$C1 > ~/rf_logs/eval_stage2_${Z}_$N.log 2>&1 ) &
done
wait
echo "$(date) stage 2 done"
