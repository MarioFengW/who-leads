#!/bin/bash
# Stage B follow-up: is the RL correction too small to switch BC-13 between following and leading?
# Same as rl_role_oracle / rl_role_noctx, but the residual may move the hand 3x further (RES_SCALE=1.5).
# RES_SCALE must also be set at evaluation. Usage: bash run_stageB2.sh [STEPS=600000]
set -e; cd "$(dirname "$0")"; . .venv/bin/activate; export MUJOCO_GL=egl RES_SCALE=1.5
STEPS=${1:-600000}; NENV=${NENV:-12}
FAMILY=role TRIES=5 ORACLE=1 NENV=$NENV nohup python rl_train.py policies_practice pr2_force_hist $STEPS rl_models/rl_role_oracle_rs15 > logs/role_oracle_rs15.log 2>&1 &
FAMILY=role TRIES=5 ORACLE=0 NENV=$NENV nohup python rl_train.py policies_practice pr2_force_hist $STEPS rl_models/rl_role_noctx_rs15 > logs/role_noctx_rs15.log 2>&1 &
wait
for m in oracle_rs15 noctx_rs15; do
  FAMILY=role NPROC=${NPROC:-24} python eval_series.py rl_models/rl_role_$m.zip 40 2 eval_role_$m.json 2>&1 | grep -v -E "WARN|INFO" | sed "s/^/$m /"
done
echo STAGEB2 DONE
