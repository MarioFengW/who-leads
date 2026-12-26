#!/bin/bash
set -eo pipefail
D=$(cd "$(dirname "$0")" && pwd)
export PATH="$HOME/miniconda3/envs/robofactory/bin:$PATH"
RF=$HOME/RoboFactory_rx/robofactory
export PYTHONPATH="$(dirname "$RF"):$RF/policy/Diffusion-Policy"
export RF_RENDER_BACKEND=cpu RF_POLICY_DEVICE=cpu CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 LP_NUM_THREADS=3
source "$HOME/rf_vk/env.sh"
cd "$RF"
seed=$1; c=$2; export MODE=$3
out=$HOME/rf_logs/oracle-lb-v1/$MODE
mkdir -p "$out"
f=$out/${seed}_$c
exec 9>"$f.lock"
flock -n 9 || exit 2
if [[ -s $f.log ]]; then exit 0; fi
case $c in
  normal) extra=();;
  late) extra=(--late-agent 1 --late-sub 6);;
  slow) extra=(--slow-agent 1 --slow-factor 0.5);;
  reverse) extra=(--late-agent 0 --late-sub 6);;
  *) exit 2;;
esac
echo "$(date) start $seed $c $MODE"
python "$D/oracle.py" --config=configs/table/lift_barrier.yaml --data-num=150 --checkpoint-num=150 \
  --render-mode=sensors -o=rgb -b=cpu -n 1 -s "$seed" --quiet --fast --max-steps=40 \
  "${extra[@]}" --ckpt-dirs=LiftBarrier-rf_Agent0_150_seed100_ep150,LiftBarrier-rf_Agent1_150_seed100_ep150 > "$f.part" 2>&1
tail -1 "$f.part" | grep '^WAITS ' > "$f.waits"
sed -i '$d' "$f.part"
tail -1 "$f.part" | grep -Ex 'success|failed'
mv "$f.part" "$f.log"
echo "$(date) done $seed $c $MODE"
