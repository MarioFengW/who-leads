#!/usr/bin/env bash
set -eo pipefail
source "$(dirname "$0")/intent_env.sh"
run() {
    local task=$1 scene=$2 mode=$3 cap=${4:-200} dest=$HOME/rf_logs/intent-$1
    local name=LocalTwoRobotsStackCube-rf cfg=two_robots_stack_cube epoch=60
    if [[ $task == lift ]]; then name=LiftBarrier-rf; cfg=lift_barrier; epoch=150; fi
    local prefix=$dest/$mode/$scene suffix=150_seed100_ep$epoch
    if [[ $cap == 1 ]]; then prefix=$dest/check/$mode-$scene; fi
    mkdir -p "$(dirname "$prefix")"
    if grep -qx '[01]' "$prefix.txt" 2>/dev/null; then return; fi
    echo "$(date) $task $scene $mode $cap"
    INTENT_TASK=$task MESSAGE=$mode ADAPTER="$dest/${5:-intent}.pt" CHANNEL_LOG="$prefix.json" \
        python "$C/intent_eval.py" --config=configs/table/$cfg.yaml --data-num=150 \
        --checkpoint-num="$epoch" --render-mode=sensors -o=rgb -b=cpu -n 1 -s "$scene" \
        --quiet --fast --max-steps="$cap" --ckpt-dirs="${name}_Agent0_$suffix,${name}_Agent1_$suffix" \
        >"$prefix.log" 2>&1 || { tail -15 "$prefix.log"; return 1; }
    test -s "$prefix.json"
    case "$(tail -1 "$prefix.log")" in
        success) echo 1 >"$prefix.txt";;
        failed) echo 0 >"$prefix.txt";;
        *) tail -10 "$prefix.log"; return 1;;
    esac
}
books() {
    local dest=$HOME/rf_logs/intent-$1
    if [[ ! -s $dest/books.pt ]]; then python "$C/fit_books.py" "$dest" >"$dest/books.log" 2>&1; fi
}
if [[ $1 == smoke ]]; then
    books stack
    run lift 1100 0to1 1 smoke
    run stack 1100 bits2 1
    run stack 1100 only_random 1
    echo 'Smoke complete'
    exit 0
fi
task=${1:?}
[[ $task == stack || $task == lift ]]
dest=$HOME/rf_logs/intent-$task
exec 8>"$dest/channel.lock"
flock -n 8 || exit 1
trap 'echo "$(date) $task failure line $LINENO"' ERR
until [[ -s $dest/intent.pt ]]; do
    if flock -n "$dest/train.lock" true && [[ ! -s $dest/intent.pt ]]; then exit 1; fi
    sleep 20
done
books "$task"
for scene in {1000..1009}; do
    for mode in self full 0to1 1to0; do run "$task" "$scene" "$mode"; done
done
for scene in {1000..1009}; do
    for mode in only_closing only_closed only_random bits1 bits2 bits4 bits8 mute_closing mute_closed mute_random; do
        run "$task" "$scene" "$mode"
    done
    if [[ $task == stack ]]; then
        for mode in only_release mute_release; do run "$task" "$scene" "$mode"; done
    fi
done
echo "$(date) $task complete"
