#!/bin/bash
# Train one RoboFactory per-arm DP policy (same args as policy/Diffusion-Policy/train.sh,
# but wandb disabled, no resume, and checkpoints moved to a per-seed folder afterwards).
# Usage: bash train_one.sh <agent_id> <seed>
set -e
AGENT=$1; SEED=$2; TASK=${TASK:-LiftBarrier-rf}; N=${N:-150}  # N = zarr suffix: 150, or h1/h2 (demo halves)
RF=${RF:-$HOME/RoboFactory/robofactory}
cd $RF
export PATH=${RF_PY_BIN:-$HOME/miniconda3/envs/robofactory/bin}:$PATH HYDRA_FULL_ERROR=1 CUDA_VISIBLE_DEVICES=0
ZARR=${ZARR:-${TASK}}  # zarr name prefix (lets several demo variants share one env TASK)
SRC=checkpoints/${ZARR}_Agent${AGENT}_${N}  # train.py saves under the zarr stem
DST=checkpoints/${OUT:-${ZARR}_Agent${AGENT}_${N}_seed${SEED}_ep${EPOCHS:-300}}
if [ -e "$SRC" ]; then echo "refusing: $SRC exists (move it first)"; exit 1; fi
python ./policy/Diffusion-Policy/train.py --config-name=robot_dp.yaml \
  task.name=${TASK} task.dataset.zarr_path="data/zarr_data/${ZARR}_Agent${AGENT}_${N}.zarr" \
  training.debug=False training.seed=${SEED} training.device="cuda:0" training.resume=False \
  exp_name=${TASK}-robot_dp-train logging.mode=disabled \
  training.num_epochs=${EPOCHS:-300} training.checkpoint_every=${EPOCHS:-300} $EXTRA_HYDRA
mv $SRC $DST
if [ -n "$STRIP" ]; then  # drop optimizer state (eval only needs the weights): roughly halves the 1.5 GB checkpoint
  python - $DST/${EPOCHS:-300}.ckpt <<'EOF'
import os, sys, torch, dill
p = sys.argv[1]; d = torch.load(p, pickle_module=dill, map_location='cpu')
d['state_dicts'].pop('optimizer', None)
torch.save(d, p + '.tmp', pickle_module=dill); os.replace(p + '.tmp', p)
EOF
fi
echo "DONE agent=$AGENT seed=$SEED -> $DST"
