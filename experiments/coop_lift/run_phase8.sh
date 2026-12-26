#!/bin/bash
# Phase 8 pipeline: teacher round 0 (shared), then per variant: train, 2 DAgger rounds, eval on 8 partners.
# SEED=k (default 0) gives separate student dirs data/p8_<variant>_s<k> (round 0 teacher data is shared).
# Usage: [SEED=1] GL=egl NPROC=8 bash run_phase8.sh [N0=300] [NDAG=150] [NEVAL=30] [VARIANTS="touch sight both"]
set -e
cd "$(dirname "$0")"; . .venv/bin/activate
export MUJOCO_GL=${GL:-egl} PYOPENGL_PLATFORM=${GL:-egl}
N0=${1:-300}; NDAG=${2:-150}; NEVAL=${3:-30}; VARS=${4:-"touch sight both"}
mkdir -p logs
for V in $VARS; do
  # round 0 (teacher drives) is shared by all variants that draw images the same way
  if [ "$V" = potcam ]; then R0N=p8_r0_hide; else R0N=p8_r0; fi
  R0=data/$R0N; mkdir -p $R0
  if [ ! -f $R0/done ]; then python cam_student.py collect $R0 0 $N0 $V 2>&1 | grep -v -E "WARN|INFO"; touch $R0/done; fi
  SEED=${SEED:-0}; export SEED
  if [ "$SEED" = 0 ]; then D=data/p8_$V; else D=data/p8_${V}_s$SEED; fi; mkdir -p $D
  for f in $R0/r0_ep*.npz; do ln -sf ../$R0N/$(basename $f) $D/; done
  python cam_student.py train $D $V
  for R in 1 2; do
    python cam_student.py collect $D $R $NDAG $V 2>&1 | grep -v -E "WARN|INFO"
    python cam_student.py train $D $V
  done
  python cam_student.py eval $D $V $NEVAL 2>&1 | grep -v -E "WARN|INFO"
done
echo PHASE8 DONE
