#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
export MPLCONFIGDIR=/tmp/rplplot
name=joint21
extra=()
if [[ ${2:-} == bar ]]; then
    name=bar21
    extra=(--shared-frame)
fi
out="runs/$name-${1:?smoke or full}"
case "$1" in
 smoke) steps=32768 delay=8192 ramp=8192 ckpt=16384 log=8192 ;;
 full) steps=50000000 delay=7500000 ramp=2500000 ckpt=2500000 log=100000 ;;
 *) exit 1 ;;
esac
mkdir -p runs
mkdir "$out"
git rev-parse HEAD > "$out/base.txt"
git diff -- scripts/tidycarry/train_ppo.py > "$out/trainer.patch"
cp scripts/tidycarry/joint_{run.sh,eval.py,key42.py} src/who_leads/envs/tidycarry/joint_frame.py "$out/"
.venv/bin/python scripts/tidycarry/train_ppo.py --centralized "${extra[@]}" --output-dir "$out" \
 --torch-threads 1 --seed 21 --lanes 16 --batch-size 4096 --robot-steps "$steps" \
 --ramp-from empty-short:1,empty-long:1 --ramp-delay "$delay" --ramp-steps "$ramp" \
 --scenes T1:4,T1e:4,empty-short:2 --penalty-ramp "$ramp" --contact-ends \
 --r-strain 0.5 --r-idle 0.003 --r-spin 0.05 --ent-coef 0.003 --r-bump 0.05 \
 --checkpoint-every "$ckpt" --log-every "$log" --eval-n 0
.venv/bin/python scripts/tidycarry/joint_eval.py "$out" "$1"
.venv/bin/python scripts/tidycarry/joint_key42.py "$out"
