#!/usr/bin/env bash
set -eo pipefail
D=$(cd "$(dirname "$0")" && pwd)
export RF=$HOME/RoboFactory_rx/robofactory
export PATH="$HOME/miniconda3/envs/robofactory/bin:$PATH"
export PYTHONPATH="$(dirname "$RF"):$RF/policy/Diffusion-Policy:${PYTHONPATH:-}"
export RF_RENDER_BACKEND=cpu LP_NUM_THREADS=3 OMP_NUM_THREADS=2 RF_REACTIVE=0 RF_MAX_EP_STEPS=1500
source "$HOME/rf_vk/env.sh"
cd "$RF"
mkdir -p comm
exec 9>comm/demos.lock
flock -n 9 || exit 1
for pair in PlaceFood:place_food TwoRobotsStackCube:two_robots_stack_cube; do
  name=${pair%:*}-rf
  [[ -f comm/$name.ready ]] && continue
  echo "$(date) starting $name"
  base=comm/$name/motionplanning/d
  if [[ ! -f comm/$name.generated ]]; then
    python -m robofactory.planner.run -c configs/table/${pair#*:}.yaml -o=rgb --render-mode=sensors -b=cpu -n 150 --only-count-success --num-procs 3 --record-dir comm --traj-name d >comm/$name.log 2>&1
    touch comm/$name.generated
  fi
  for ext in json h5; do
    test -s "$base.$ext"
    dst=data/h5_data/Comm$name.$ext
    [[ "$dst" -ef "$base.$ext" ]] || ln -s "$PWD/$base.$ext" "$dst"
  done
  python "$D/../h5_to_zarr_stream.py" "Comm$name" 150 2 >comm/$name.convert
  python "$D/validate.py" "$name"
  touch comm/$name.ready
  echo "$(date) ready $name"
done
