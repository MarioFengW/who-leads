#!/bin/bash
# Delay follow-up (Lift Barrier, A0+A1, seeds 1000-1049): finish D2 (arm 1 two steps late) and
# check symmetry with arm 0 one step late (E1). D1 = 8/50, both arms late (control) = 39/50, on time = 38/50.
D=$(dirname $(readlink -f $0)); T=LiftBarrier-rf; E=150
A0=${T}_Agent0_150_seed100_ep$E; A1=${T}_Agent1_150_seed100_ep$E
for job in "D2 1 2" "E1 0 1"; do set -- $job
  RF_POLICY_DEVICE=cpu OMP_NUM_THREADS=4 LP_NUM_THREADS=3 NPAR=3 EP=$E MAXSTEPS=100 SEED1=1049 \
    EXTRA="--delay-agent $2 --delay-steps $3" ROOT=$HOME/rf_logs/eval_delay bash $D/eval_jobs.sh $1:$A0:$A1
done
echo "$(date) delay2 done"
