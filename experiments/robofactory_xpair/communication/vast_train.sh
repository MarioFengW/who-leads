#!/usr/bin/env bash
set -eo pipefail
export NUMPY_MADVISE_HUGEPAGE=0
C=$(cd "$(dirname "$0")" && pwd)
source "$C/../vast/env.sh"
cd "$RF"
export PYTHONPATH="$(dirname "$RF"):$RF/policy/Diffusion-Policy:${PYTHONPATH:-}"
export OPENBLAS_NUM_THREADS=1
mkdir -p ~/run
exec 9>~/run/lock
flock -n 9 || exit 1
trap 'echo "$(date -u) ERROR line $LINENO" >&2' ERR
prepare() {
    local t=$1
    [[ ! -e ~/run/$t.prepared ]] || return 0
    echo "$(date -u) waiting $t"
    until test -f ~/inputs/$t.ready; do sleep 10; done
    for ext in h5 json; do
        ln -sfn ~/inputs/$t/motionplanning/d.$ext data/h5_data/Comm$t.$ext
    done
    echo "$(date -u) converting $t"
    python "$C/fast_convert.py" "$t" >~/run/$t.convert
    python "$C/validate.py" "$t"
    touch ~/run/$t.prepared
}
train() {
    local t=$1 mode=$2 arm=$3 ep=$4 stem=$2$1_Agent${3}_150
    local target=checkpoints/${stem}_seed100_ep$ep/$ep.ckpt
    if [[ -s $target && -f ~/run/$stem.done ]]; then return 0; fi
    local options="task.shape_meta.obs.agent_pos.shape=[16]"
    if [[ $mode = Joint ]]; then
        options+=" task.shape_meta.obs.head_cam.shape=[3,240,640] task.shape_meta.action.shape=[16]"
    fi
    echo "$(date -u) start $stem $ep epochs"
    TASK=$t ZARR=$mode$t EPOCHS=$ep EXTRA_HYDRA="$options" bash "$C/../train_one.sh" "$arm" 100 >~/run/$stem.log 2>&1 || return 1
    test -s "$target" || return 1
    touch ~/run/$stem.done
    echo "$(date -u) finished $stem"
}
t=TwoRobotsStackCube-rf
prepare "$t"
for mode in Local Peer; do
    train "$t" "$mode" 0 60 &
    pid=$!
    sleep 35
    failed=0
    train "$t" "$mode" 1 60 || failed=1
    wait "$pid" || failed=1
    test "$failed" = 0
done
for t in TwoRobotsStackCube-rf PlaceFood-rf; do
    prepare "$t"
    ep=60
    if [[ $t = PlaceFood-rf ]]; then ep=58; fi
    if [[ ! -e ~/run/$t.joint ]]; then
        python "$C/joint_data.py" "$t"
        touch ~/run/$t.joint
    fi
    train "$t" Joint 0 "$ep"
done
echo "$(date -u) all six complete"
