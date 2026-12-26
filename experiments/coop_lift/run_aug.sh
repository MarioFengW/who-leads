#!/bin/bash
# Camera robustness fix: train the sight student on randomized views (AUG=1: camera pose +-5 cm, +-10 deg yaw,
# +-5 deg pitch, brightness 0.6-1.4 per run), same pipeline as phase 8, then the same robustness sweep.
set -e; cd "$(dirname "$0")"; . .venv/bin/activate; export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl AUG=1
NPROC=${NPROC:-8}; export NPROC
R0=data/p8_r0_aug; D=data/p8_sightaug; mkdir -p $R0 $D logs
[ -f $R0/done ] || { python cam_student.py collect $R0 0 300 sight 2>&1 | grep -v -E "WARN|INFO"; touch $R0/done; }
for f in $R0/r0_ep*.npz; do ln -sf ../p8_r0_aug/$(basename $f) $D/; done
[ -f $D/student_sight_r0.pt ] || python cam_student.py train $D sight
for R in 1 2; do
  [ -f $D/student_sight_r$R.pt ] || { python cam_student.py collect $D $R 150 sight 2>&1 | grep -v -E "WARN|INFO"; python cam_student.py train $D sight; }
done
unset AUG
DIRS=$D bash run_robust.sh 10
echo AUG DONE
