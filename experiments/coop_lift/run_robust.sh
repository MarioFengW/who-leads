#!/bin/bash
# Camera robustness and "what does it look at" sweep: test-time changes only, no retraining.
# Sight students (seeds 0,1), n per partner = $1 (default 10). One eval line per (seed, condition).
set -e; cd "$(dirname "$0")"; . .venv/bin/activate; export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
N=${1:-10}; DIRS=${DIRS:-"data/p8_sight data/p8_sight_s1"}
COND=(
 "base|"
 "hide_pot|HIDE=pot"
 "hide_partner|HIDE=robot1_,gripper1_"
 "shift_x5cm|CAM_DPOS=0.05,0,0"
 "shift_y5cm|CAM_DPOS=0,0.05,0"
 "shift_z10cm|CAM_DPOS=0,0,0.10"
 "yaw5|CAM_YAW=5"
 "yaw10|CAM_YAW=10"
 "pitch5|CAM_PITCH=5"
 "noise10|IMG_NOISE=10"
 "noise25|IMG_NOISE=25"
 "dark0.7|BRIGHT=0.7"
 "bright1.3|BRIGHT=1.3"
)
for D in $DIRS; do for c in "${COND[@]}"; do
  name=${c%%|*}; vars=${c#*|}
  env $vars OUTTAG=_rob_$name NPROC=8 python cam_student.py eval $D sight $N 2>&1 | grep -v -E "WARN|INFO" | sed "s#^#$D $name #"
done; done
echo ROBUST DONE
