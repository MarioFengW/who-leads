#!/usr/bin/env bash
# Run after setup.sh. Logs and resumable per-scene results in ~/rf_logs/place_food.
set -eo pipefail
V=$(cd "$(dirname "$0")" && pwd)
source "$V/env.sh"
cd "$RF"
export ROOT=$HOME/rf_logs/place_food CONFIG=configs/table/place_food.yaml
mkdir -p "$ROOT"
exec 9>"$ROOT/lock"
flock -n 9 || exit 1
trap 'echo "$(date -u) failed at line $LINENO" >&2' ERR
export NPROC=10
# Generate each dataset separately to avoid competing with the two training processes.
declare -A epochs
for kind in RX LS; do
  if [[ $kind = RX ]]; then
    Z=PlaceFoodRx-rf
    export LOCKSTEP=" " REACTIVE="PlaceFood:place_food"
  else
    Z=PlaceFood-rf
    export LOCKSTEP="PlaceFood:place_food" REACTIVE=" "
  fi
  echo "$(date -u) generating $Z"
  bash "$V/gen_all.sh"
  test -f "data/zarr_data/$Z.ok"
  E=$(python - "$Z" <<'PY'
import sys, math, zarr
sizes = []
for arm in range(2):
    z = zarr.open(f'data/zarr_data/{sys.argv[1]}_Agent{arm}_150.zarr', 'r')
    ends = z['meta/episode_ends'][:]
    n = z['data/action'].shape[0]
    assert len(ends) == 150 and ends[-1] == n == z['data/head_camera'].shape[0]
    sizes.append(n)
assert sizes[0] == sizes[1]
print(math.ceil(35000 / (int(0.98 * sizes[0]) // 64)))
PY
)
  epochs[$kind]=$E
  echo "$(date -u) training $kind for $E epochs"
  pids=()
  for a in 0 1; do
    [[ -s checkpoints/${Z}_Agent${a}_150_seed100_ep$E/$E.ckpt ]] && continue
    if (( ${#pids[@]} )); then sleep 60; fi
    TASK=PlaceFood-rf ZARR=$Z EPOCHS=$E bash "$V/../train_one.sh" "$a" 100 > "$ROOT/train_${kind}_$a.log" 2>&1 &
    pids+=("$!")
  done
  failed=0
  for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
  (( failed == 0 ))
  for a in 0 1; do test -s "checkpoints/${Z}_Agent${a}_150_seed100_ep$E/$E.ckpt"; done
  echo "$(date -u) trained $kind"
  df -h .
done
export SEED0=1000 NPAR=5 EVAL_START_DELAY=2
for cond in normal late1 late0; do
  case $cond in
    normal) SEED1=1049; EXTRA="";;
    late1) SEED1=1029; EXTRA="--late-agent 1 --late-sub 6";;
    late0) SEED1=1029; EXTRA="--late-agent 0 --late-sub 6";;
  esac
  export SEED1 EXTRA MAXSTEPS=200
  for kind in LS RX; do
    Z=PlaceFood-rf
    if [[ $kind = RX ]]; then Z=PlaceFoodRx-rf; fi
    export EP=${epochs[$kind]}
    label=${kind}_$cond
    pair="$label:${Z}_Agent0_150_seed100_ep$EP:${Z}_Agent1_150_seed100_ep$EP"
    for workers in 5 2; do
      NPAR=$workers bash "$V/../eval_jobs.sh" "$pair"
      missing=0
      for seed in $(seq "$SEED0" "$SEED1"); do grep -qx '[01]' "$ROOT/$label/$seed.txt" || missing=1; done
      if (( ! missing )); then break; fi
    done
    (( ! missing ))
  done
done
echo "$(date -u) Place Food complete"
