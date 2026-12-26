#!/usr/bin/env bash
# PC replication. Pass the PID of any current GPU queue to wait for before training.
set -eo pipefail
D=$(cd "$(dirname "$0")" && pwd)
export RF=${RF:-$HOME/RoboFactory_rx/robofactory}
export PATH="$HOME/miniconda3/envs/robofactory/bin:$PATH"
export PYTHONPATH="$(dirname "$RF"):$RF/policy/Diffusion-Policy:${PYTHONPATH:-}"
export RF_RENDER_BACKEND=cpu LP_NUM_THREADS=3 OMP_NUM_THREADS=2
source "$HOME/rf_vk/env.sh"
cd "$RF"
Z=LiftBarrierRx-rf
export ROOT="$HOME/rf_logs/rx/seed200"
mkdir -p "$ROOT" data/{h5_data,zarr_data}
exec 9>"$ROOT/lock"
flock -n 9 || exit 1
for a in 0 1; do
  name=LiftBarrier-rf_Agent${a}_150_seed200_ep150
  test -e "checkpoints/$name" || ln -s "$HOME/RoboFactory/robofactory/checkpoints/$name" "checkpoints/$name"
  test -s "checkpoints/$name/150.ckpt"
done
if [[ ! -f data/zarr_data/$Z.ok ]]; then
  if [[ ! -f "$ROOT/generated" ]]; then
    echo "$(date) generating demos"
    RF_REACTIVE=1 RF_MAX_EP_STEPS=1500 python -m robofactory.planner.run -c configs/table/lift_barrier.yaml -o=rgb \
      --render-mode=sensors -b=cpu -n 150 --only-count-success --num-procs 2 \
      --record-dir demos_seed200 --traj-name d > "$ROOT/gen.log" 2>&1
    touch "$ROOT/generated"
  fi
  for ext in h5 json; do
    src="$PWD/demos_seed200/LiftBarrier-rf/motionplanning/d.$ext"
    test -s "$src"
    test -e "data/h5_data/$Z.$ext" || ln -s "$src" "data/h5_data/$Z.$ext"
  done
  python "$D/h5_to_zarr_stream.py" "$Z" 150 2 > "$ROOT/convert.log" 2>&1
  touch "data/zarr_data/$Z.ok"
fi
E=$(python - <<'PY'
import math, zarr
for a in range(2):
    z = zarr.open(f'data/zarr_data/LiftBarrierRx-rf_Agent{a}_150.zarr', 'r')
    assert len(z['meta/episode_ends']) == 150
    n = z['data/action'].shape[0]
    assert n == z['meta/episode_ends'][-1]
    if a == 0:
        frames = n
    assert n == frames
print(math.ceil(35000 / (int(0.98 * frames) // 64)))
PY
)
echo "$(date) ready for $E epochs per arm"
while { [[ -n "$1" ]] && kill -0 "$1" 2>/dev/null; } || pgrep -u "$USER" -f '^(/bin/)?bash .*closed_retrain[.]sh' >/dev/null; do sleep 30; done
for a in 0 1; do
  [[ -s checkpoints/${Z}_Agent${a}_150_seed200_ep$E/$E.ckpt ]] && continue
  echo "$(date) training arm $a"
  TASK=LiftBarrier-rf ZARR=$Z EPOCHS=$E bash "$D/train_one.sh" "$a" 200 > "$ROOT/train$a.log" 2>&1
  test -s "checkpoints/${Z}_Agent${a}_150_seed200_ep$E/$E.ckpt"
done
evaluate_pair() {
  local label=$1 task=$2 epoch=$3 end=$4 cap=$5 extra=$6
  echo "$(date) $label"
  EP=$epoch SEED0=1000 SEED1=$end MAXSTEPS=$cap EXTRA="$extra" NPAR=4 bash "$D/eval_jobs.sh" \
    "$label:${task}_Agent0_150_seed200_ep$epoch:${task}_Agent1_150_seed200_ep$epoch"
  for scene in $(seq 1000 "$end"); do grep -qx '[01]' "$ROOT/$label/$scene.txt"; done
}
for condition in normal late1 slow1; do
  case "$condition" in
    normal) args=(1049 100 "");;
    late1) args=(1029 100 "--late-agent 1 --late-sub 6");;
    slow1) args=(1029 200 "--slow-agent 1 --slow-factor 0.5");;
  esac
  evaluate_pair "LS_$condition" LiftBarrier-rf 150 "${args[@]}"
  evaluate_pair "RX_$condition" "$Z" "$E" "${args[@]}"
done
echo "$(date) complete"
