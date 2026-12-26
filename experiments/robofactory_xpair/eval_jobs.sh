#!/bin/bash
# Evaluate several pairings on LiftBarrier, seed-major order (seed 1000 for every pair, then 1001, ...),
# so if time runs out every pair has the same seeds done. Same per-episode command as eval_multi.sh
# (seeds 1000..1099, -b cpu, rgb, sensors) plus --ckpt-dirs and --fast.
# Usage: NPAR=6 EP=50 bash eval_jobs.sh NAME:CKPT0:CKPT1 [NAME:CKPT0:CKPT1 ...]
NPAR=${NPAR:-4}; EP=${EP:-50}; MAXPAR=${MAXPAR:-6}; [ $NPAR -gt $MAXPAR ] && NPAR=$MAXPAR  # ~4 GB RAM per episode process
RF=${RF:-$HOME/RoboFactory/robofactory}; ROOT=${ROOT:-$HOME/rf_logs/eval_ep$EP}
cd $RF; [ -z "$RF_NO_VK" ] && source $HOME/rf_vk/env.sh
export PATH=${RF_PY_BIN:-$HOME/miniconda3/envs/robofactory/bin}:$PATH RF_RENDER_BACKEND=${RF_RENDER_BACKEND:-cpu} LP_NUM_THREADS=${LP_NUM_THREADS:-4} OMP_NUM_THREADS=${OMP_NUM_THREADS:-2}
run() {
  NAME=$1; C0=$2; C1=$3; S=$4; OUT=$ROOT/$NAME; mkdir -p $OUT
  [ -f $OUT/$S.txt ] && return
  if [ -n "$RF_NO_VK" ]; then  # GPU box: an episode needs ~1.5 GB for rendering + policy. Don't start while any
    # training runs (a training that starts next to evals can run out of memory), or while the card is full
    while pgrep -f "Diffusion-Policy/train.py" >/dev/null || \
      [ $(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1) -lt ${EVAL_MIN_FREE_MB:-2500} ]; do
      sleep $((60 + RANDOM % 60)); done
  fi
  python "${RF_EVAL_SCRIPT:-./policy/Diffusion-Policy/eval_multi_dp.py}" --config=${CONFIG:-configs/table/lift_barrier.yaml} \
    --data-num=${DATANUM:-150} --checkpoint-num=$EP --render-mode=sensors -o=rgb -b=cpu -n 1 -s $S --quiet \
    --fast --max-steps=${MAXSTEPS:-250} $EXTRA --ckpt-dirs=$C0,$C1 > $OUT/$S.log 2>&1
  L=$(tail -n 1 $OUT/$S.log)
  if [[ $L == *success* ]]; then echo 1 > $OUT/$S.txt; elif [[ $L == *failed* ]]; then echo 0 > $OUT/$S.txt; fi
}
export -f run; export ROOT EP MAXSTEPS CONFIG EXTRA DATANUM
[ -n "$RF_NO_VK" ] && sleep ${EVAL_START_DELAY:-150}  # let a training that is about to start (stage scripts) claim its GPU memory first
for S in $(seq ${SEED0:-1000} ${SEED1:-1099}); do for P in "$@"; do echo "${P//:/ } $S"; done; done \
  | xargs -P $NPAR -L 1 bash -c 'run "$@"' _
for P in "$@"; do N=${P%%:*}; echo "$N: $(cat $ROOT/$N/*.txt 2>/dev/null | awk "{s+=\$1} END {print s\"/\"NR}")"; done
