#!/usr/bin/env bash
set -eo pipefail
C=$(cd "$(dirname "$0")" && pwd)
R=$HOME/RoboFactory_rx/robofactory
out=$HOME/rf_logs/partners
mkdir -p "$out"
exec 7>"$out/lock"
flock -n 7 || exit 1
export PATH="$HOME/miniconda3/envs/robofactory/bin:$PATH" PYTHONPATH="$HOME/RoboFactory_rx:$R/policy/Diffusion-Policy"
export RF_RENDER_BACKEND=cpu RF_REACTIVE=0 LP_NUM_THREADS=3 RF_POLICY_DEVICE=cpu CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
source "$HOME/rf_vk/env.sh"
cd "$R"
if [[ ${1:-} != --resume-local ]]; then
prefix=$(realpath --relative-to=checkpoints "${ORIGINAL_CKPTS:?Set ORIGINAL_CKPTS or pass --resume-local}")
python -u "$C/partners.py" configs/table/place_food.yaml "$out/food-closed" "$prefix"/PlaceFood-rf_Agent{0,1}_150_seed100_ep58/58.ckpt
python "$C/partner_report.py" "$out/food-closed"
fi
failed=0
ulimit -c 0

# Match both communication pilots to the corresponding causal Local checkpoints.
for item in TwoRobotsStackCube:two_robots_stack_cube PlaceFood:place_food; do
    name=${item%:*}-rf
    dest="$out/local-$name"
    while true; do
        shopt -s nullglob
        first=(checkpoints/Local${name}_Agent0_150_seed100_ep*/*.ckpt)
        second=(checkpoints/Local${name}_Agent1_150_seed100_ep*/*.ckpt)
        if (( ${#first[@]} == 1 && ${#second[@]} == 1 )); then break; fi
        if flock -n comm/pilot.lock true; then echo "Missing Local weights for $name"; exit 1; fi
        sleep 60
    done
    # A native planner abort should cost at most the current trial.
    for seed in {1000..1049}; do
        if [[ -s "$dest/$seed-EE.json" && -s "$dest/$seed-DD.json" &&
              -s "$dest/$seed-DE.json" && -s "$dest/$seed-ED.json" ]]; then continue; fi
        for attempt in 1 2; do
            echo "$(date) $name scene $seed attempt $attempt"
            if python -u "$C/partners.py" "configs/table/${item#*:}.yaml" "$dest" \
                "${first[0]#checkpoints/}" "${second[0]#checkpoints/}" --local \
                --start "$seed" --stop "$((seed+1))"; then
                break
            else
                status=$?
            fi
            case $status in 134|139) ;; *) exit "$status";; esac
            if [[ $attempt == 2 ]]; then
                echo "$(date) unresolved native crash $name $seed" | tee -a "$out/crashes.log"
                failed=1
            fi
        done
    done
    python "$C/partner_report.py" "$dest"
done
exit "$failed"
