#!/bin/bash
set -eo pipefail
[[ $(hostname) == meow2 && ${CUDA_VISIBLE_DEVICES:-} =~ ^[0-9]+$ ]] || exit 2
P=${RPL_SCRATCH:?Set RPL_SCRATCH}
D=$P/RPL/oracle50
RF=$P/RPL/RoboFactory_rx/robofactory
export PATH=$P/envs/rf/bin:$PATH PYTHONPATH=$P/RPL/RoboFactory_rx:$RF/policy/Diffusion-Policy
export MS_ASSET_DIR=$P/.cache/maniskill XDG_CACHE_HOME=$P/.cache
export RF_POLICY_DEVICE=cuda:0 RF_RENDER_BACKEND=gpu
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=2
cd "$RF"
family=$1
case $family in
  smoke) z=LiftBarrier-rf; ep=150; prefix=; seed=100; end=1000;;
  LS|RX)
    test -f "$D/$family.ready"
    z=LiftBarrier-rf; ep=150
    if [[ $family == RX ]]; then z=LiftBarrierRx-rf; ep=121; fi
    prefix=$(realpath --relative-to=checkpoints "$D/weights")/
    seed=200; end=1049;;
  *) exit 2;;
esac
out=$D/$family
mkdir -p "$out"
exec 8>"$D/eval.lock"
flock -n 8 || exit 1
ckpts="${prefix}${z}_Agent0_150_seed${seed}_ep$ep,${prefix}${z}_Agent1_150_seed${seed}_ep$ep"
for s in $(seq 1000 "$end"); do
  for m in base lift both; do
    mkdir -p "$out/$m"
    f=$out/$m/${s}_normal
    [[ -s $f.log ]] && continue
    echo "$(date) GPU $CUDA_VISIBLE_DEVICES $family $s $m" | tee -a "$out/progress"
    MODE=$m python "$D/oracle.py" --config=configs/table/lift_barrier.yaml --data-num=150 --checkpoint-num="$ep" \
      --render-mode=sensors -o=rgb -b=cpu -n 1 -s "$s" --quiet --fast --max-steps=40 --ckpt-dirs="$ckpts" \
      > "$f.part" 2>&1 || { tail -25 "$f.part"; exit 1; }
    tail -1 "$f.part" | grep '^WAITS ' > "$f.waits"
    sed -i '$d' "$f.part"
    tail -1 "$f.part" | grep -Ex 'success|failed'
    mv "$f.part" "$f.log"
  done
  python "$D/normal50.py" "$out" "$out"
done
echo "$(date) complete" | tee -a "$out/progress"
touch "$out/complete"
