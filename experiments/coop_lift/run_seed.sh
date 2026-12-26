#!/bin/bash
# Full replicate of the headline comparison for one training seed:
# cheap peeking demos -> BC-9 -> 2 self-imitation rounds -> BC-13 -> residual RL (RL-1),
# plus the expensive feel-teacher BC-10, all evaluated on the 8 benchmark partners (n per partner).
# Usage: bash run_seed.sh SEED NENV NPROC N_EVAL      e.g. bash run_seed.sh 1 13 12 30
set -e
S=$1; NENV=${2:-13}; NP=${3:-12}; N=${4:-30}; D=policies_seed$S
export MUJOCO_GL=egl SEED=$S NPROC=$NP MODES=force HISTS=1
mkdir -p $D/feel rl_models logs
t0=$(date +%s)
NAME=pool python bc_pool.py data/pool_demos.npy $D            > logs/s${S}_bc9.log 2>&1      # BC-9 (cheap demos)
NAME=pool python bc_pool.py data/feel_demos.npy $D/feel       > logs/s${S}_bc10.log 2>&1     # BC-10 (expensive demos)
python practice.py $D pool_force_hist force 1 240 $D/practice_r1.npy > logs/s${S}_pr1.log 2>&1
NAME=pr1 python bc_pool.py data/pool_demos.npy,$D/practice_r1.npy $D > logs/s${S}_bc12.log 2>&1
python practice.py $D pr1_force_hist force 1 240 $D/practice_r2.npy  > logs/s${S}_pr2.log 2>&1
NAME=pr2 python bc_pool.py data/pool_demos.npy,$D/practice_r1.npy,$D/practice_r2.npy $D > logs/s${S}_bc13.log 2>&1   # BC-13
echo "BC done in $(( $(date +%s) - t0 )) s"
NENV=$NENV DEVICE=cpu FAMILY=pool python rl_train.py $D pr2_force_hist 1000000 rl_models/rl1_s$S > logs/s${S}_rl.log 2>&1
echo "RL done in $(( $(date +%s) - t0 )) s"
POLDIR=$D OUT=eval_seed${S}_bc.json python evaluate2.py . $N > logs/s${S}_eval_bc.log 2>&1
python eval_rl.py rl_models/rl1_s$S.zip $D pr2_force_hist $N eval_seed${S}_rl.json > logs/s${S}_eval_rl.log 2>&1
echo "seed $S all done in $(( $(date +%s) - t0 )) s"
