#!/bin/bash
# Q3: how many teacher demos does the camera (sight) student need? Behavior cloning on the first N
# round-0 teacher demos only (no DAgger), then the 8-partner benchmark. Compare with DAgger (data/p8_sight).
# Usage: GL=egl NPROC=8 bash run_q3.sh [NS="25 50 100 200 300"] [NEVAL=30]
set -e
cd "$(dirname "$0")"; . .venv/bin/activate
export MUJOCO_GL=${GL:-egl} PYOPENGL_PLATFORM=${GL:-egl}
NS=${1-"25 50 100 200 300"}; NEVAL=${2:-30}
for N in $NS; do
  D=data/q3_sight_n$N; mkdir -p $D
  ls data/p8_r0/r0_ep*.npz | head -n $N | while read f; do ln -sf ../p8_r0/$(basename $f) $D/; done
  [ -f $D/student_sight_r0.pt ] || python cam_student.py train $D sight
  python cam_student.py eval $D sight $NEVAL 2>&1 | grep -v -E "WARN|INFO"
done
echo Q3 DONE
# N=600 (fair comparison with DAgger, which adds 300 student-driven runs): 300 extra teacher demos
# collected with another seed into data/p8_r0b, linked in as r0_ep1xxx.
if [ "${WITH600:-0}" = 1 ]; then
  mkdir -p data/p8_r0b
  [ -f data/p8_r0b/done ] || { SEED=7 python cam_student.py collect data/p8_r0b 0 300 sight 2>&1 | grep -v -E "WARN|INFO"; touch data/p8_r0b/done; }
  D=data/q3_sight_n600; mkdir -p $D
  for f in data/p8_r0/r0_ep*.npz; do ln -sf ../p8_r0/$(basename $f) $D/; done
  for f in data/p8_r0b/r0_ep*.npz; do b=$(basename $f); ln -sf ../p8_r0b/$b $D/r0_ep1${b#r0_ep0}; done
  [ -f $D/student_sight_r0.pt ] || python cam_student.py train $D sight
  python cam_student.py eval $D sight $NEVAL 2>&1 | grep -v -E "WARN|INFO"
  echo Q3 600 DONE
fi
