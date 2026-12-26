#!/usr/bin/env bash
# PC queue. Reuse completed checkpoints and completed episodes on restart.
set -eo pipefail
C=$(cd "$(dirname "$0")" && pwd)
export RF=$HOME/RoboFactory_rx/robofactory
export PATH="$HOME/miniconda3/envs/robofactory/bin:$PATH"
export PYTHONPATH="$(dirname "$RF"):$RF/policy/Diffusion-Policy:${PYTHONPATH:-}"
export RF_RENDER_BACKEND=cpu LP_NUM_THREADS=3 OMP_NUM_THREADS=2
source "$HOME/rf_vk/env.sh"
cd "$RF"
exec 8>comm/pilot.lock
flock -n 8 || exit 1
trap 'echo "$(date) pilot error at line $LINENO"' ERR

rollout() {
    local mode=$1 scene=$2 out="comm/$TASK/$1/$2"
    local stem=$mode$TASK suffix=150_seed100_ep$E
    if grep -qx '[01]' "$out.txt" 2>/dev/null; then return; fi
    CHANNEL=$mode python "$C/evaluate.py" --config="configs/table/$config.yaml" \
        --data-num=150 --checkpoint-num="$E" --render-mode=sensors -o=rgb -b=cpu \
        -n 1 -s "$scene" --quiet --fast --max-steps=200 \
        --ckpt-dirs="${stem}_Agent0_$suffix,${stem}_Agent1_$suffix" >"$out.log" 2>&1 || return 1
    case "$(tail -1 "$out.log")" in
        success) echo 1 >"$out.txt";;
        failed) echo 0 >"$out.txt";;
        *) return 1;;
    esac
}
export -f rollout
export C
for pair in PlaceFood:place_food TwoRobotsStackCube:two_robots_stack_cube; do
    export TASK=${pair%:*}-rf config=${pair#*:}
    echo "$(date) waiting for $TASK"
    until test -f "comm/$TASK.ready"; do
        if flock -n comm/demos.lock true && ! test -f "comm/$TASK.ready"; then
            echo "Demo generation stopped. Check ~/rf_logs/comm-data.log"; exit 1
        fi
        sleep 30
    done
    E=$(python - "$TASK" <<'PY'
import math, sys, zarr, numpy as np
from diffusion_policy.common.sampler import get_val_mask
ends = zarr.open(f'data/zarr_data/Local{sys.argv[1]}_Agent0_150.zarr', 'r')['meta/episode_ends'][:]
lengths = np.diff(np.r_[0, ends])
# Horizon 8, 2 left and 7 right padding give length + 2 train windows.
batches = sum((lengths + 2)[~get_val_mask(len(ends), 0.02, 42)]) // 64
print(math.ceil(35000/batches))
PY
)
    export E
    for mode in Local Peer; do
        mkdir -p "comm/$TASK/$mode"
        for a in 0 1; do
            dest=checkpoints/${mode}${TASK}_Agent${a}_150_seed100_ep$E
            test ! -s "$dest/$E.ckpt" || continue
            echo "$(date) training $TASK $mode arm $a for $E epochs"
            ZARR="$mode$TASK" EPOCHS="$E" EXTRA_HYDRA='task.shape_meta.obs.agent_pos.shape=[16]' \
                bash "$C/../train_one.sh" "$a" 100 >"comm/$TASK/$mode/train$a.log" 2>&1
            test -s "$dest/$E.ckpt"
        done
    done
    echo "$(date) $TASK paired evaluation"
    for s in $(seq 1000 1049); do
        echo "Local $s"; echo "Peer $s"
    done | xargs -P 3 -n 2 bash -c 'rollout "$@"' _
    python "$C/report.py" "$TASK"
done
echo "$(date) pilot complete"
