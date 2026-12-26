#!/bin/bash
# Lift Barrier: lockstep vs reactive policies under partner perturbations (same eval code, scenes 1000-1049).
#   LS = lockstep (official 150 demos, seed 100, 150 epochs; trained on the PC, optimizer/raw weights stripped)
#   RX = reactive demos (seed 100, 121 epochs = 35k steps)
# Late: hold for N sub-actions (6 = one policy step, ~1.2 s): 3 ~ 0.5 s, 6 ~ 1.2 s, 10 ~ 2 s.
# Usage: source env.sh; nohup bash lb_compare.sh > ~/rf_logs/lb_compare.log 2>&1 &
V=$(cd $(dirname $0) && pwd); source $V/env.sh
LS0=LiftBarrier-rf_Agent0_150_seed100_ep150; LS1=LiftBarrier-rf_Agent1_150_seed100_ep150
RX0=LiftBarrierRx-rf_Agent0_150_seed100_ep121; RX1=LiftBarrierRx-rf_Agent1_150_seed100_ep121
R=$HOME/rf_logs/lb_compare
ev() {  # ev <name> <ckpt0> <ckpt1> <epoch for both> <extra args>
  # eval_multi_dp loads checkpoints/<dir>/<EP>.ckpt for both arms, so mixed-epoch pairs get a symlinked copy
  CONFIG=configs/table/lift_barrier.yaml MAXSTEPS=100 NPAR=${NPAR:-6} EP=$4 SEED1=${SEED1:-1049} EXTRA="$5" ROOT=$R \
    EVAL_START_DELAY=5 bash $V/../eval_jobs.sh $1:$2:$3 | tail -n 1
}
cd $RF/checkpoints
# stranger pairs mix epoch 150 and 121: expose both under one epoch number
for d in $RX0 $RX1; do [ -e $d/150.ckpt ] || ln -s $PWD/$d/121.ckpt $d/150.ckpt; done
# Priority order (DP sampling makes eval GPU-bound, ~1 episode/min): normal on 50 scenes, perturbations on 30
S30=1029
ev RX_normal $RX0 $RX1 121 ""; ev LS_normal $LS0 $LS1 150 ""
for C in "late1_1.2s|--late-agent 1 --late-sub 6" "slow1_0.5|--slow-agent 1 --slow-factor 0.5" \
         "late1_0.5s|--late-agent 1 --late-sub 3" "late1_2s|--late-agent 1 --late-sub 10" \
         "late0_1.2s|--late-agent 0 --late-sub 6"; do
  SEED1=$S30 ev LS_${C%%|*} $LS0 $LS1 150 "${C#*|}"; SEED1=$S30 ev RX_${C%%|*} $RX0 $RX1 121 "${C#*|}"
  [ "${C%%|*}" = slow1_0.5 ] && { SEED1=$S30 ev stranger_LS0_RX1 $LS0 $RX1 150 ""; SEED1=$S30 ev stranger_RX0_LS1 $RX0 $LS1 150 ""; }
done
echo "$(date) lb_compare done"
