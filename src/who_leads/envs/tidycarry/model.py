"""Build the MuJoCo model of a scene: floor, walls, obstacles, two bases, the bar and two wrists.

Each robot is a base box on three joints (slide x, slide y, hinge yaw, world axes; it never touches
the floor) plus a compliant wrist welded to the bar. The wrist is a chain of two small bodies:

    base -> [3 slides, 2K / 2D] -> wrist_mid -> [3 hinges, then 3 slides, 2K / 2D] -> wrist == bar

Two translational spring-dampers of 2K / 2D in series equal one of K / D, so the hinges sit midway
between the base's grasp point and the bar, where a single 6-axis spring would put its rotational
part. Hinge order is vertical, then long axis, then across: later axes turn with earlier ones, so
the second stage and the hinges' last two axes are in bar axes. The outer wrist body is welded
to the bar at the grasp point. Force and torque sensors on the outer wrist body give the wrench
the wrist passes to the bar.

The wrist bodies' masses (Params.wrist_body_mass) are taken off the base and the bar, so the
total masses are exact.

Contacts: only these pairs can touch, and every touch is an event (see env.py):
bar-floor (drop), base-wall/obstacle and bar-wall/obstacle (collision), base-base (collision).
"""

from __future__ import annotations

import math

import mujoco

from who_leads.envs.tidycarry.params import Params
from who_leads.envs.tidycarry.scene import Scene, Shape

# collision bits: a geom pair touches if (contype_a & conaffinity_b) or (contype_b & conaffinity_a)
FLOOR, BASE, BAR, STATIC = 1, 2, 4, 8
_COLLIDE = {
    "floor": (FLOOR, BAR),
    "base": (BASE, BASE | STATIC),
    "bar": (BAR, FLOOR | STATIC),
    "static": (STATIC, BASE | BAR),
}

ROBOT_NAMES = ("robot0", "robot1")


def _f(*values) -> str:
    return " ".join(f"{v:.9g}" for v in values)


def _contact(kind: str) -> str:
    contype, conaffinity = _COLLIDE[kind]
    return f'contype="{contype}" conaffinity="{conaffinity}"'


def _static_geom(name: str, shape: Shape, height: float, rgba: str) -> str:
    x, y = shape.center
    if shape.type == "cylinder":
        size = _f(shape.radius, height / 2)
    else:
        size = _f(*shape.half, height / 2)
    return (f'<geom name="{name}" type="{shape.type}" pos="{_f(x, y, height / 2)}" size="{size}" '
            f'euler="0 0 {shape.yaw:.9g}" rgba="{rgba}" {_contact("static")}/>')


def _robot_xml(i: int, p: Params) -> str:
    name = ROBOT_NAMES[i]
    kt, dt = p.wrist_k, p.wrist_d
    kr, dr = p.wrist_rot_k, p.wrist_rot_d  # (long axis = x, across = y, vertical = z)
    mw, iw = p.wrist_body_mass, p.wrist_body_inertia
    hb = p.base_height / 2
    yaw_i = p.base_yaw_inertia
    color = ("0.25 0.45 0.85 1", "0.9 0.55 0.2 1")[i]

    def slides(suffix: str) -> str:
        return "".join(
            f'<joint name="{name}_t{a}{suffix}" type="slide" axis="{ax}" '
            f'stiffness="{2 * k:.9g}" damping="{2 * d:.9g}"/>'
            for a, ax, k, d in zip("xyz", ("1 0 0", "0 1 0", "0 0 1"), kt, dt, strict=True)
        )

    hinges = "".join(
        f'<joint name="{name}_r{a}" type="hinge" axis="{ax}" '
        f'stiffness="{k:.9g}" damping="{d:.9g}"/>'
        for a, ax, k, d in (("z", "0 0 1", kr[2], dr[2]), ("x", "1 0 0", kr[0], dr[0]),
                            ("y", "0 1 0", kr[1], dr[1]))
    )
    return f"""
    <body name="{name}" pos="0 0 0">
      <inertial pos="0 0 {hb:.9g}" mass="{p.base_mass - mw:.9g}"
                diaginertia="{_f(yaw_i, yaw_i, yaw_i)}"/>
      <joint name="{name}_x" type="slide" axis="1 0 0"/>
      <joint name="{name}_y" type="slide" axis="0 1 0"/>
      <joint name="{name}_yaw" type="hinge" axis="0 0 1"/>
      <geom name="{name}_base" type="box" pos="0 0 {hb:.9g}"
            size="{_f(p.base_length / 2, p.base_width / 2, hb)}" rgba="{color}" {_contact("base")}/>
      <site name="{name}_grasp" pos="0 0 {p.grasp_height:.9g}" size="0.02"/>
      <body name="{name}_wrist_mid" pos="0 0 {p.grasp_height:.9g}">
        <inertial pos="0 0 0" mass="{mw:.9g}" diaginertia="{_f(iw, iw, iw)}"/>
        {slides("1")}
        <body name="{name}_wrist" pos="0 0 0">
          <inertial pos="0 0 0" mass="{mw:.9g}" diaginertia="{_f(iw, iw, iw)}"/>
          {hinges}
          {slides("2")}
          <site name="{name}_wrist_site" size="0.02"/>
        </body>
      </body>
    </body>"""


def build_xml(scene: Scene, p: Params) -> str:
    h = p.obstacle_height
    # names match the scene: arena_0..3 = outer walls (left, right, bottom, top), wall_k =
    # scene.walls[k], obstacle_k = scene.obstacles[k]; contact events use these names
    statics = [_static_geom(f"arena_{k}", s, h, "0.6 0.6 0.6 1")
               for k, s in enumerate(scene.outer_walls())]
    statics += [_static_geom(f"wall_{k}", s, h, "0.6 0.6 0.6 1")
                for k, s in enumerate(scene.walls)]
    statics += [_static_geom(f"obstacle_{k}", s, h, "0.5 0.5 0.55 1")
                for k, s in enumerate(scene.obstacles)]
    w, d = scene.arena
    g = p.grasp_offset
    bar_mass = p.bar_mass - 2 * p.wrist_body_mass
    # weld: relpose = pose of the wrist in the bar's frame; the anchor (in the wrist's frame) is the
    # wrist origin, i.e. the grasp point. Robot 0's wrist frame is the bar frame at the minus end;
    # robot 1's is turned by pi (it faces the partner) at the plus end.
    welds = "".join(
        f'<weld name="{n}_grip" body1="bar" body2="{n}_wrist" anchor="0 0 0" '
        f'relpose="{_f(s * g, 0, 0, *q)}" solref="0.004 1" solimp="0.999 0.999 0.001 0.5 2"/>'
        for n, s, q in ((ROBOT_NAMES[0], -1, (1, 0, 0, 0)), (ROBOT_NAMES[1], 1, (0, 0, 0, 1)))
    )
    sensors = "".join(
        f'<force name="{n}_force" site="{n}_wrist_site"/>'
        f'<torque name="{n}_torque" site="{n}_wrist_site"/>'
        for n in ROBOT_NAMES
    )
    return f"""
<mujoco model="tidycarry">
  <compiler angle="radian"/>
  <option timestep="{p.substep:.9g}" gravity="0 0 {-p.gravity:.9g}" integrator="implicitfast"
          solver="Newton" iterations="20" tolerance="1e-8"/>
  <default>
    <geom condim="3" friction="0.5 0.005 0.0001" solref="0.012 1" solimp="0.9 0.95 0.001 0.5 2"/>
  </default>
  <worldbody>
    <light pos="{_f(w / 2, d / 2, 8)}" dir="0 0 -1" directional="true"/>
    <geom name="floor" type="plane" pos="{_f(w / 2, d / 2, 0)}"
          size="{_f(w / 2 + 1, d / 2 + 1, 0.1)}"
          rgba="0.85 0.85 0.8 1" {_contact("floor")}/>
    {"".join(statics)}
    {_robot_xml(0, p)}
    {_robot_xml(1, p)}
    <body name="bar" pos="0 0 {p.grasp_height:.9g}">
      <freejoint name="bar_free"/>
      <geom name="bar" type="box"
            size="{_f(p.bar_length / 2, p.bar_width / 2, p.bar_thickness / 2)}"
            mass="{bar_mass:.9g}" rgba="0.8 0.2 0.15 1" {_contact("bar")}/>
      <site name="bar_minus" pos="{_f(-g, 0, 0)}" size="0.02"/>
      <site name="bar_plus" pos="{_f(g, 0, 0)}" size="0.02"/>
    </body>
  </worldbody>
  <equality>{welds}</equality>
  <sensor>{sensors}</sensor>
</mujoco>"""


def build_model(scene: Scene, p: Params) -> mujoco.MjModel:
    return mujoco.MjModel.from_xml_string(build_xml(scene, p))


def quat_yaw(yaw: float) -> tuple[float, float, float, float]:
    return (math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2))
