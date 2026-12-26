#!/usr/bin/env bash
set -eo pipefail
[[ $CONTAINER_ID == "$1" && $1 =~ ^[0-9]+$ ]]
source /root/rfenv/bin/activate
if [[ -f /etc/vulkan/icd.d/nvidia_icd.json ]]; then export VK_ICD_FILENAMES=/etc/vulkan/icd.d/nvidia_icd.json; fi
export RF_RENDER_BACKEND=gpu RF_POLICY_DEVICE=cuda:0 CUDA_VISIBLE_DEVICES=0 RF_NO_VK=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONPATH=/root/stack:/root/stack/robofactory/policy/Diffusion-Policy
export ADAPTER=/root/channel/intent.pt INTENT_TASK=stack
cd /root/stack/robofactory
mkdir -p /root/results
export OUT=/root/results
trial() {
    local mode=$1 scene=$2 cap=$3 prefix=$OUT/$1/$2
    local w=LocalTwoRobotsStackCube-rf suffix=150_seed100_ep60
    if [[ $cap != 200 ]]; then prefix=$OUT/check/$mode-$scene; fi
    mkdir -p "$(dirname "$prefix")"
    if grep -qx '[01]' "$prefix.txt" 2>/dev/null; then return 0; fi
    echo "$(date -u) START $scene $mode $cap"
    local start=$SECONDS
    CHANNEL_LOG="$prefix.json" MESSAGE=$mode timeout 2400 python /root/channel/communication/intent_eval.py \
        --config=configs/table/two_robots_stack_cube.yaml --data-num=150 --checkpoint-num=60 \
        --render-mode=sensors -o=rgb -b=cpu -n 1 -s "$scene" --quiet --fast --max-steps="$cap" \
        --ckpt-dirs="${w}_Agent0_$suffix,${w}_Agent1_$suffix" >"$prefix.log" 2>&1 || {
            tail -12 "$prefix.log"; return 255; }
    [[ -s $prefix.json ]] || return 255
    case "$(tail -1 "$prefix.log")" in
        success) echo 1 >"$prefix.txt";;
        failed) echo 0 >"$prefix.txt";;
        *) tail -10 "$prefix.log"; return 255;;
    esac
    echo "$(date -u) DONE $scene $mode $cap $((SECONDS-start)) seconds"
}
export -f trial
exec 8>"$OUT/lock"
flock -n 8 || exit 1
case "$2" in
    benchmark)
        (cd /root/weights; sha256sum -c weights.sha)
        trial bits2 1100 12
        ;;
    pilot)
        test -s "$OUT/check/bits2-1100.txt"
        for scene in {1000..1009}; do
            for mode in self full 0to1 1to0 bits1 bits2 bits4 bits8 only_closing only_closed only_release only_random mute_closing mute_closed mute_release mute_random; do
                echo "$mode $scene 200"
            done
        done | xargs -P "${3:-4}" -n3 bash -c 'trial "$@"' _
        test "$(find "$OUT" -name '10??.txt' |wc -l)" = 160
        echo "$1" > "$OUT/complete"
        ;;
    *) exit 2;;
esac
