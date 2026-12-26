#!/bin/bash
# Stage C, Q7: how many distinct partners must training include? Residual PPO from BC-13 on role partners,
# but only K fixed partner styles (K=2 is one leader + one follower). Unlimited = rl_role_noctx (Stage B).
# Then the 40-partner role benchmark (1 try each is enough: no memory). Usage: bash run_stageC.sh [KS="2 4 8 16"] [STEPS=600000]
set -e; cd "$(dirname "$0")"; . .venv/bin/activate; export MUJOCO_GL=egl
KS=${1-"2 4 8 16"}; STEPS=${2:-600000}; NENV=${NENV:-6}
for K in $KS; do
  [ -f rl_models/rl_role_k$K.zip ] || FAMILY=role NSTYLES=$K NENV=$NENV nohup python rl_train.py policies_practice pr2_force_hist $STEPS rl_models/rl_role_k$K > logs/role_k$K.log 2>&1 &
done
wait
for K in $KS; do
  FAMILY=role NPROC=${NPROC:-24} python eval_series.py rl_models/rl_role_k$K.zip 40 2 eval_role_k$K.json 2>&1 | grep -v -E "WARN|INFO" | sed "s/^/K=$K /"
done
echo STAGEC DONE
