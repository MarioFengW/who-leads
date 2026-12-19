"""Left-right mirror of TidyCarry: scene, observation and action (RUN-PLAN "symmetric brain").

Mirror = reflect the world across the arena's horizontal midline (y -> H - y), so every yaw becomes
-yaw. Each robot keeps its end of the bar (the minus end maps to the minus end), so seats do not
swap. In a robot's own frame the mirror is y -> -y:

- polar vectors (positions, velocities, forces, the bar's long and up axes, the goal):
  (x, y, z) -> (x, -y, z);
- axial vectors (angular velocity, torque): (x, y, z) -> (-x, y, -z);
- own heading in the world (cos yaw, sin yaw) -> (cos yaw, -sin yaw);
- obstacle slots: centre y and sin(2 yaw) change sign;
- action (forward, left, turn) -> (forward, -left, -turn).

`mirror_obs(observe(scene)) == observe(mirror_scene(scene))` and, with mirrored actions, the
mirrored world stays the mirror image (tests/test_tidycarry_mirror.py, wrist noise off: the noise
is drawn in the world frame, so it does not mirror).

Use: a policy run through the mirror (`mirror_obs` on its input, `mirror_action` on its output)
is the same robot with every left-right habit flipped (it goes round the post on the other side).
"""

from __future__ import annotations

import dataclasses

import numpy as np

from who_leads.envs.tidycarry.obs import N_NEAREST, OBS_DIM, SLOT_SIZE
from who_leads.envs.tidycarry.scene import Scene, Shape

_POLAR = (1.0, -1.0, 1.0)
_AXIAL = (-1.0, 1.0, -1.0)
_SLOT = (1.0, 1.0, 1.0, -1.0, 1.0, 1.0, 1.0, -1.0)  # present, is_box, cx, cy, hx, hy, cos2, sin2

OBS_SIGN = np.array(
    (1.0, -1.0)  # 0-1 heading
    + (1.0, -1.0, -1.0)  # 2-4 vx, vy, yaw rate
    + _POLAR  # 5-7 bar centre
    + _POLAR  # 8-10 bar long axis
    + _POLAR  # 11-13 bar up axis
    + _POLAR  # 14-16 bar linear velocity
    + _AXIAL  # 17-19 bar angular velocity
    + _POLAR  # 20-22 wrist force
    + _AXIAL  # 23-25 wrist torque
    + _POLAR  # 26-28 goal
    + _SLOT * N_NEAREST,  # 29-92 obstacle slots
    dtype=np.float32)
assert OBS_SIGN.shape == (OBS_DIM,)
assert len(_SLOT) == SLOT_SIZE

ACTION_SIGN = np.array((1.0, -1.0, -1.0), dtype=np.float32)


def mirror_obs(obs: np.ndarray) -> np.ndarray:
    """Mirror the first OBS_DIM numbers of each row; extra columns (time left) pass unchanged."""
    out = np.array(obs, dtype=np.float32, copy=True)
    out[..., :OBS_DIM] *= OBS_SIGN
    return out


def mirror_action(action: np.ndarray) -> np.ndarray:
    return np.asarray(action, dtype=np.float32) * ACTION_SIGN


def _mirror_shape(s: Shape, h: float) -> Shape:
    return dataclasses.replace(s, center=(s.center[0], h - s.center[1]), yaw=-s.yaw)


def mirror_scene(scene: Scene) -> Scene:
    """The scene reflected across y = H / 2 (H = arena height)."""
    h = scene.arena[1]
    return dataclasses.replace(
        scene,
        walls=tuple(_mirror_shape(s, h) for s in scene.walls),
        obstacles=tuple(_mirror_shape(s, h) for s in scene.obstacles),
        start_center=(scene.start_center[0], h - scene.start_center[1]),
        start_yaw=-scene.start_yaw,
        goal=(scene.goal[0], h - scene.goal[1]),
    )
