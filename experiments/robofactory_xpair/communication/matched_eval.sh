#!/usr/bin/env bash
# Score Joint on the same PC GPU as Local and Peer. Skip missing checkpoints.
set -eo pipefail
C=$(cd "$(dirname "$0")" && pwd)
R=$HOME/RoboFactory_rx/robofactory
export PATH="$HOME/miniconda3/envs/robofactory/bin:$PATH" PYTHONPATH="$HOME/RoboFactory_rx:$R/policy/Diffusion-Policy"
export RF_RENDER_BACKEND=cpu RF_POLICY_DEVICE=cuda:0 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 LP_NUM_THREADS=3
source "$HOME/rf_vk/env.sh"
cd "$R"
exec 7>comm/joint.lock
flock -n 7 || exit 1
score() {
    local mode=$1 s=$2 program=joint_eval w1
    local out=comm/$task/$mode w=${mode}${task}_Agent0_150_seed100_ep$ep
    mkdir -p "$out"
    if grep -qx '[01]' "$out/$s.txt" 2>/dev/null; then return; fi
    w1=$w
    if [[ $mode = Local ]]; then
        program=evaluate
        w1=${w/Agent0/Agent1}
    fi
    echo "$(date) evaluating $task $mode $s"
    CHANNEL=$mode python "$C/$program.py" --config="configs/table/$cfg.yaml" --data-num=150 --checkpoint-num="$ep" \
      --render-mode=sensors -o=rgb -b=cpu -n 1 -s "$s" --quiet --fast --max-steps=200 \
      --ckpt-dirs="$w,$w1" >"$out/$s.log" 2>&1
    case "$(tail -1 "$out/$s.log")" in
        success) echo 1 >"$out/$s.txt";;
        failed) echo 0 >"$out/$s.txt";;
        *) tail -8 "$out/$s.log"; exit 1;;
    esac
}
while true; do
    missing=0
    for s in $(seq 1000 1049); do
        for item in TwoRobotsStackCube:two_robots_stack_cube PlaceFood:place_food; do
            task=${item%:*}-rf; cfg=${item#*:}; ep=60
            if [[ $task = PlaceFood-rf ]]; then ep=58; fi
            if [[ ! -s checkpoints/Joint${task}_Agent0_150_seed100_ep$ep/$ep.ckpt ]]; then
                missing=1
                continue
            fi
            score Joint "$s"
            # Get an early matched sample before the main queue reaches Stack Cube.
            if [[ $ep = 60 && $s -lt 1005 ]] && ! grep -q 'TwoRobotsStackCube-rf paired evaluation' ~/rf_logs/comm-pilot.log; then
                score Local "$s"
            fi
        done
    done
    if [[ $missing = 0 ]]; then break; fi
    sleep 60
done
echo "$(date) joint complete"
