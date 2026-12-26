#!/usr/bin/env bash
set -eo pipefail
C=$(cd "$(dirname "$0")" && pwd)
R=$HOME/RoboFactory_rx/robofactory
export PATH="$HOME/miniconda3/envs/robofactory/bin:$PATH" PYTHONPATH="$HOME/RoboFactory_rx:$R/policy/Diffusion-Policy"
export RF_RENDER_BACKEND=cpu RF_REACTIVE=0 LP_NUM_THREADS=1 RF_POLICY_DEVICE=cpu CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1
source "$HOME/rf_vk/env.sh"
cd "$R"
out=$HOME/rf_logs/contribution
mkdir -p "$out"
exec 7>"$out/$1-$2.lock"
flock -n 7 || exit 1
nice -n 10 python -u "$C/contribution.py" "$1" --source "$2" "${@:3}" >> "$out/$1-$2.log" 2>&1
