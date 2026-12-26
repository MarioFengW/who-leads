#!/usr/bin/env bash
set -eo pipefail
source "$(dirname "$0")/intent_env.sh"
exec 7>"$OUT/eval.lock"
flock -n 7 || exit 1
w=LocalTwoRobotsStackCube-rf
suffix=150_seed100_ep60
run_scene() {
    local scene=$1 mode=$2 cap=$3 out=$4
    mkdir -p "$out"
    [[ ! -s "$out/$scene.txt" ]] || return 0
    echo "$(date) $scene $mode cap $cap"
    MESSAGE=$mode python "$C/intent_eval.py" --config=configs/table/two_robots_stack_cube.yaml \
        --data-num=150 --checkpoint-num=60 --render-mode=sensors -o=rgb -b=cpu \
        -n 1 -s "$scene" --quiet --fast --max-steps="$cap" \
        --ckpt-dirs="${w}_Agent0_$suffix,${w}_Agent1_$suffix" >"$out/$scene.log" 2>&1
    case "$(tail -1 "$out/$scene.log")" in
       success) echo 1 >"$out/$scene.txt";;
       failed) echo 0 >"$out/$scene.txt";;
       *) tail -10 "$out/$scene.log"; exit 1;;
    esac
}
for ckpt in smoke intent; do
    export ADAPTER="$OUT/$ckpt.pt"
    until [[ -s "$ADAPTER" ]]; do
        if flock -n "$OUT/train.lock" true && [[ ! -s "$ADAPTER" ]]; then exit 1; fi
        sleep 15
    done
    if [[ $ckpt = smoke ]]; then
        run_scene 1100 full 1 "$OUT/check"
    fi
done
# Defer longer simulations until the main local/peer queue frees its workers.
until flock -n comm/pilot.lock true; do sleep 60; done
for scene in $(seq 1000 1009); do
    for mode in self state full; do
        run_scene "$scene" "$mode" 200 "$OUT/$mode"
    done
done
echo "$(date) pilot complete"
