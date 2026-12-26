#!/usr/bin/env bash
set -eo pipefail
C=$(cd "$(dirname "$0")" && pwd)
R=$HOME/RoboFactory_rx/robofactory
export PATH="$HOME/miniconda3/envs/robofactory/bin:$PATH" PYTHONPATH="$HOME/RoboFactory_rx:$R/policy/Diffusion-Policy"
export RF_RENDER_BACKEND=cpu RF_POLICY_DEVICE=cpu CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 LP_NUM_THREADS=3
source "$HOME/rf_vk/env.sh"
cd "$R"
exec 7>comm/joint.lock
flock -n 7 || exit 1
for s in $(seq 1000 1049); do
    for item in TwoRobotsStackCube:two_robots_stack_cube PlaceFood:place_food; do
        task=${item%:*}-rf
        ep=60
        if [[ $task = PlaceFood-rf ]]; then ep=58; fi
        w=Joint${task}_Agent0_150_seed100_ep$ep
        out=comm/$task/Joint
        mkdir -p "$out"
        if [[ -s "$out/$s.txt" ]]; then continue; fi
        echo "$(date) waiting $w $s"
        until [[ -s checkpoints/$w/$ep.ckpt ]]; do sleep 120; done
        echo "$(date) evaluating $task $s"
        nice -n 8 python "$C/joint_eval.py" --config=configs/table/${item#*:}.yaml --data-num=150 --checkpoint-num="$ep" \
          --render-mode=sensors -o=rgb -b=cpu -n 1 -s "$s" --quiet --fast --max-steps=200 \
          --ckpt-dirs="$w,$w" >"$out/$s.log" 2>&1
        case "$(tail -1 "$out/$s.log")" in
            success) echo 1 >"$out/$s.txt";;
            failed) echo 0 >"$out/$s.txt";;
            *) exit 1;;
        esac
    done
done
echo "$(date) joint complete"
