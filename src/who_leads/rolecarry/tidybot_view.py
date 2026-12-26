"""Draws the carry with real-looking robots: Stanford TidyBot bases with Kinova Gen3 arms (demo app
v2, spec v3 section 8).

This is a picture only. A second MuJoCo model holds the arena, the bar and two TidyBots; every frame
its bases and bar are copied from the environment's state and the arm joints come from inverse
kinematics. It is never stepped and never writes to the environment, so physics and policy are the
same with or without it.

Two things differ from the real robot, because the shared physics puts the grasp point straight
above the base centre, where the TidyBot's arm stands: the arm is drawn 0.20 m further back, and the
gripper holds a small handle on the bar from above (a level gripper would cut through the arm).
"""

from __future__ import annotations

import math
from pathlib import Path

import mujoco
import numpy as np

from who_leads.envs.tidycarry import Params
from who_leads.envs.tidycarry.scene import Scene, Shape

MODEL = Path(__file__).resolve().parent / "assets" / "tidybot" / "tidybot.xml"
COLORS = ((0.25, 0.45, 0.85, 1.0), (0.9, 0.55, 0.2, 1.0))  # seat 0 blue, seat 1 orange, as in 2D
ARM_BACK = 0.20  # m, arm mount behind the base centre
ARM_MOUNT_Z = 0.335  # m, from the TidyBot model
PLATE_BACK = 0.155  # m, the mounting plate ends flush with the body
ARM = tuple(f"joint_{k}" for k in range(1, 8))
HOME = np.array([0.0, -0.35, math.pi, -2.2, 0.0, -1.0, math.pi / 2])  # elbow up, gripper down
FINGERS = (("driver", 0.60), ("spring_link", 0.60), ("follower", -0.60), ("coupler", 0.0))
GRIP_ABOVE = 0.03  # m, pinch point above the bar's centre plane (on the handle)
MODES = ("third", "close", "first", "top")
# (samples per pixel, shadows), best first; the renderer goes down until a frame is fast enough
QUALITY = ((4, True), (0, True), (0, False))
FRAME_BUDGET_MS = 30.0


def _robot(color) -> mujoco.MjSpec:
    s = mujoco.MjSpec.from_file(str(MODEL))
    s.body("gen3/base_link").pos = [-ARM_BACK, 0, ARM_MOUNT_Z]
    for g in s.body("base_link").geoms:
        if g.meshname == "body":
            g.material = ""
            g.rgba = color
        elif g.meshname == "arm_plate":  # coloured too: the body is hidden from above
            g.material = ""
            g.rgba = color
            g.pos = [-PLATE_BACK, 0, 0]
    return s


def _static(shape: Shape, height: float, rgba: str) -> str:
    x, y = shape.center
    size = shape.radius if shape.type == "cylinder" else f"{shape.half[0]} {shape.half[1]}"
    return (
        f'<geom type="{shape.type}" pos="{x} {y} {height / 2}" size="{size} {height / 2}" '
        f'euler="0 0 {shape.yaw}" rgba="{rgba}"/>'
    )


def build_model(scene: Scene, p: Params) -> mujoco.MjModel:
    h = p.obstacle_height
    w, d = scene.arena
    gx, gy = scene.goal
    statics = [_static(s, h, "0.70 0.73 0.77 1") for s in scene.outer_walls()]
    # a few mm of height apart, so that the tops of overlapping obstacles do not flicker
    statics += [
        _static(s, h + 0.003 * (k + 1), "0.47 0.51 0.59 1")
        for k, s in enumerate((*scene.walls, *scene.obstacles))
    ]
    handles = "".join(
        f'<geom type="box" pos="{x} 0 0.022" size="0.045 0.011 0.022" rgba="0.2 0.2 0.22 1"/>'
        for x in (-p.grasp_offset, p.grasp_offset)
    )
    spec = mujoco.MjSpec.from_string(f"""
<mujoco model="carry_view">
  <compiler angle="radian"/>
  <visual>
    <headlight ambient="0.32 0.32 0.32" diffuse="0.30 0.30 0.30" specular="0.1 0.1 0.1"/>
    <global offwidth="1280" offheight="960"/>
  </visual>
  <asset>
    <texture type="skybox" builtin="gradient" rgb1="0.80 0.87 0.94" rgb2="0.96 0.97 0.99"
             width="64" height="384"/>
    <texture name="floor" type="2d" builtin="checker" rgb1="0.80 0.81 0.82" rgb2="0.74 0.75 0.77"
             width="256" height="256"/>
    <material name="floor" texture="floor" texrepeat="1 1" texuniform="true" specular="0.1"/>
  </asset>
  <default><geom contype="0" conaffinity="0"/></default>
  <worldbody>
    <light pos="{w / 2} {d / 2} 8" dir="0.25 0.2 -1" directional="true" diffuse="0.5 0.5 0.5"/>
    <geom type="plane" pos="{w / 2} {d / 2} 0" size="{w / 2 + 1} {d / 2 + 1} 0.1"
          material="floor"/>
    <geom type="cylinder" pos="{gx} {gy} 0.002" size="1.0 0.002" rgba="0.72 0.88 0.77 1"/>
    <geom type="cylinder" pos="{gx} {gy} 0.005" size="{p.success_radius} 0.005"
          rgba="0.15 0.68 0.32 1"/>
    {"".join(statics)}
    <body name="bar">
      <freejoint name="bar"/>
      <geom name="bar" type="box" rgba="0.8 0.2 0.15 1" mass="1"
            size="{p.bar_length / 2} {p.bar_width / 2} {p.bar_thickness / 2}"/>
      {handles}
    </body>
  </worldbody>
</mujoco>""")
    for i, color in enumerate(COLORS):
        robot = _robot(color)
        spec.worldbody.add_frame().attach_body(robot.body("base_link"), f"r{i}/", "")
    return spec.compile()


class TidyBotView:
    """Poses the drawing model from the environment's state."""

    def __init__(self, scene: Scene, p: Params):
        self.p = p
        self.model = m = build_model(scene, p)
        self.data = mujoco.MjData(m)

        def qadr(name: str) -> int:
            return int(m.jnt_qposadr[m.joint(name).id])

        self._base = [[qadr(f"r{i}/joint_{a}") for a in ("x", "y", "th")] for i in (0, 1)]
        self._arm = [np.array([qadr(f"r{i}/{n}") for n in ARM]) for i in (0, 1)]
        self._dof = [
            np.array([m.jnt_dofadr[m.joint(f"r{i}/{n}").id] for n in ARM]) for i in (0, 1)
        ]
        ids = [m.joint(f"r0/{n}").id for n in ARM]
        limits = [m.jnt_range[j] if m.jnt_limited[j] else (-np.inf, np.inf) for j in ids]
        self._lo, self._hi = np.array(limits).T
        self._site = [m.site(f"r{i}/pinch_site").id for i in (0, 1)]
        self._bar = qadr("bar")
        for i in (0, 1):
            for side in ("left", "right"):
                for name, q in FINGERS:
                    self.data.qpos[qadr(f"r{i}/{side}_{name}_joint")] = q
        self._jac = np.zeros((6, m.nv))
        self.error = np.zeros((2, 2))  # last arm error per robot: m, rad

    def _target(self, i: int, pos: np.ndarray, mat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Pinch pose: straight down onto the handle, fingers closing across the bar."""
        side = -1.0 if i == 0 else 1.0
        x, z = mat[:, 0] * side, mat[:, 2]  # x: away from the partner
        point = pos + x * self.p.grasp_offset + z * GRIP_ABOVE
        return point, np.stack([x, np.cross(-z, x), -z], axis=1)

    def _solve_arm(self, i: int, point: np.ndarray, mat: np.ndarray, iters: int) -> None:
        m, d, q, dof = self.model, self.data, self._arm[i], self._dof[i]
        quat, rot = np.zeros(4), np.zeros(3)
        for k in range(iters + 1):
            mujoco.mj_kinematics(m, d)
            mujoco.mj_comPos(m, d)
            site = self._site[i]
            dp = point - d.site_xpos[site]
            mujoco.mju_mat2Quat(quat, (mat @ d.site_xmat[site].reshape(3, 3).T).ravel())
            mujoco.mju_quat2Vel(rot, quat, 1.0)
            self.error[i] = np.linalg.norm(dp), np.linalg.norm(rot)
            if k == iters or (k > 0 and self.error[i][0] < 5e-4 and self.error[i][1] < 5e-3):
                return
            mujoco.mj_jacSite(m, d, self._jac[:3], self._jac[3:], site)
            jac = self._jac[:, dof]
            step = np.clip(np.concatenate([dp, rot]), -0.3, 0.3)
            pinv = jac.T @ np.linalg.inv(jac @ jac.T + 1e-4 * np.eye(6))
            rest = HOME - d.qpos[q]  # spare joint: keep the elbow near the home posture
            rest[[0, 6]] = 0.0
            dq = pinv @ step + (np.eye(len(ARM)) - pinv @ jac) @ rest * 0.1
            d.qpos[q] = np.clip(d.qpos[q] + dq, self._lo, self._hi)

    def update(self, raw: dict, fresh: bool = False) -> None:
        """Copy one environment state. `fresh`: a new game, so start the arms from home."""
        d = self.data
        for i in (0, 1):
            d.qpos[self._base[i]] = raw["robot_pose"][i]
            if fresh:
                d.qpos[self._arm[i]] = HOME
        d.qpos[self._bar : self._bar + 3] = raw["bar_pos"]
        d.qpos[self._bar + 3 : self._bar + 7] = raw["bar_quat"]
        mat = np.array(raw["bar_mat"], float)
        for i in (0, 1):
            self._solve_arm(i, *self._target(i, np.array(raw["bar_pos"], float), mat),
                            100 if fresh else 12)
        mujoco.mj_kinematics(self.model, d)
        mujoco.mj_comPos(self.model, d)  # the light and the free body's frame are drawn from here
        mujoco.mj_camlight(self.model, d)


def set_camera(cam: mujoco.MjvCamera, mode: str, raw: dict, arena, human_seat: int) -> None:
    """`third`, `first` and `top` are the views of demo app v1; `close` is nearer to the robots."""
    bx, by = float(raw["bar_pos"][0]), float(raw["bar_pos"][1])
    cam.azimuth = 90.0  # W / up stays up on the screen
    if mode == "top":
        cam.lookat[:] = [arena[0] / 2, arena[1] / 2, 0.2]
        cam.distance, cam.elevation = 13.5, -89.0
    elif mode == "first":
        rx, ry = raw["robot_pose"][human_seat, :2]
        cam.lookat[:] = [bx, by, 0.55]
        cam.distance, cam.elevation = 3.2, -22.0
        cam.azimuth = math.degrees(math.atan2(by - ry, bx - rx))
    elif mode == "close":
        cam.lookat[:] = [bx, by, 0.55]
        cam.distance, cam.elevation = 4.2, -34.0
    else:
        cam.lookat[:] = [bx, by, 0.35]
        cam.distance, cam.elevation = 7.0, -42.0
