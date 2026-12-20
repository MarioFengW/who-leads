"""Every physical number of the shared carry environment, in one frozen dataclass.

Frames used throughout the package:
- World: origin at the arena's bottom-left corner, x right, y up, z up. Metres, radians.
- Bar: x along the bar (minus end -> plus end), y across it, z up.
- Robot i's bar frame: the bar frame turned so that x points from robot i's own end toward the
  partner's end (robot 0: the bar frame; robot 1: the bar frame turned by pi). Actions use it, so
  the two seats are the same under a 180 degree turn of the world.
- Robot frame: x = the base's forward axis. At reset each robot faces its partner.

Sources of the numbers: docs/unified-env-spec.md (table "數值") and docs/unified-env/EVIDENCE.md.
"""

from __future__ import annotations

from dataclasses import dataclass

TWIST_MODES = ("rigid", "stiff", "free_yaw")


@dataclass(frozen=True)
class Params:
    # --- how the wrist handles twisting (spec open item 1) -------------------------------------
    # Team decision (Dec 18): "free_yaw" (option c) is the default, as the most realistic.
    # "rigid"   (spec option b; learned short trips in the earlier pilot): the base yaw rate and yaw
    #           acceleration are capped at what the bar can follow (max_speed / grasp_offset =
    #           0.625 rad/s and 0.625 rad/s^2), an over-speed command scales the robot's whole
    #           twist (turn included), linear and yaw command changes ramp together, and the wrist's
    #           rotational stiffness is the 1x reference (4 / 6 / 6 N·m/rad).
    # "stiff"   (spec option a): the TidyBot caps as given (1.57 rad/s, 1.57 rad/s^2), separate
    #           linear and yaw ramps, rotational stiffness 10x (40 / 60 / 60 N·m/rad). Turns tend
    #           to twist the wrist past the detach moment.
    # "free_yaw" (spec option c, DEFAULT; spec v3 2.1): the "stiff" servo and wrist, except that
    #           the wrist is soft about the vertical axis (free_yaw_k, free_yaw_d), like the arm's
    #           joints following the bar: the base can turn at the TidyBot's full rate without
    #           twisting the bar. The relative base-bar yaw is limited to +-yaw_limit (the arm's
    #           reach); past it the robot loses its grip (detach).
    twist_mode: str = "free_yaw"
    free_yaw_k: float = 0.5  # N·m/rad, small restoring stiffness about the vertical axis
    free_yaw_d: float = 0.6  # N·m·s/rad
    yaw_limit: float | None = 2.0943951023931953  # rad (120 deg); None = no limit

    # --- robot base (TidyBot++ paper: 34 kg base + about 12 kg arm) ----------------------------
    base_length: float = 0.54  # along the robot's forward axis x (m)
    base_width: float = 0.50  # along the robot's y axis (m)
    base_height: float = 0.375  # collision box top (m); the arm is drawn only, it has no geometry
    base_mass: float = 46.0  # kg, base + arm

    # --- bar --------------------------------------------------------------------------------------
    bar_length: float = 1.8
    bar_width: float = 0.16  # a flat plate, pinched by a horizontal gripper
    bar_thickness: float = 0.004
    bar_mass: float = 1.92
    grasp_offset: float = 0.80  # grasp points at +-0.80 m from the bar centre
    grasp_height: float = 0.60  # m above the floor

    # --- wrist: spring-damper between the base and the bar, in the wrist's own axes ---------------
    # Translational (x, y, z); z is vertical. N/m and N·s/m.
    wrist_k: tuple[float, float, float] = (1200.0, 1200.0, 4000.0)
    wrist_d: tuple[float, float, float] = (36.0, 36.0, 70.0)
    # Rotational, 1x reference, about (bar long axis, across axis, vertical); N·m/rad, N·m·s/rad.
    # The damping keeps the same damping ratio on the 1.8 m, 1.92 kg bar at every stiffness scale:
    # d = d1 * sqrt(scale).
    wrist_rot_k_1x: tuple[float, float, float] = (4.0, 6.0, 6.0)
    wrist_rot_d_1x: tuple[float, float, float] = (0.06, 0.525, 0.60)
    stiff_rot_scale: float = 10.0  # rotational scale used by "stiff" and "free_yaw"

    # --- detach: the wrench the Kinova Gen3 can hold in its weakest direction at its continuous
    # joint torque limits (wrist actuator 9 N·m). |F| or |M| above it for detach_time -> detach.
    detach_force: float = 22.0  # N, norm of the total force (includes the bar's weight share)
    detach_moment: float = 3.8  # N·m, norm, about the grasp point
    detach_time: float = 0.020  # s

    # --- base velocity servo (real TidyBot software caps) -----------------------------------------
    max_speed: float = 0.5  # m/s, grasp-point speed
    max_accel: float = 0.5  # m/s^2, command ramp
    max_yaw_rate: float = 1.57  # rad/s ("stiff", "free_yaw"; "rigid" uses max_speed / grasp_offset)
    max_yaw_accel: float = 1.57  # rad/s^2 (same rule)
    servo_gain: float = 1150.0  # N per m/s of velocity error (25 / s x base mass)
    # spec v3 2.2: >= 45 N (0.5 m/s^2 for 46 kg plus the 22 N grip limit); above about 15 N every
    # tug ends in a detach before anyone is dragged, so the exact value barely matters (was 374 N).
    push_cap: float = 65.0  # N, norm cap of the servo's xy force
    yaw_gain: float = 124.6  # N·m per rad/s (60 / s x base yaw inertia 2.076 kg·m^2)
    yaw_torque_cap: float = 124.6  # N·m

    # --- time ----------------------------------------------------------------------------------
    substep: float = 0.002  # s, MuJoCo time step
    physics_steps_per_decision: int = 2
    substeps_per_physics_step: int = 10  # one physics step = 20 ms = one replay frame

    # --- task -------------------------------------------------------------------------------------
    success_radius: float = 0.25  # bar centre to goal, xy (m)
    success_hold: float = 2.0  # s inside the radius and stopped, continuously
    # "stopped": bar centre xy speed at most this (m/s), checked at the end of each decision.
    # 10% of max_speed: a bar resting in the wrists sways well below it, a slow carry is above it.
    success_speed: float = 0.05
    time_limit: float = 45.0  # s, used by generated scenes
    # --- contacts (spec v3 section 5) --------------------------------------------------------
    # A contact = a base or the bar touching a wall/obstacle, or the two bases touching: one pair
    # of bodies touching, breaks up to contact_gap bridged (MuJoCo contact chatter: a base sliding
    # along a wall loses contact for up to 22 ms at a time); a longer break ends it and the next
    # touch is a new contact. It is a "collision" if its closing speed along the normal at onset
    # (or at any re-touch) is >= collision_speed, or it lasts longer than collision_duration;
    # otherwise a "touch". contact_ends_episode=True (default, the evaluation
    # rule) ends the episode at a collision; False (training choice) only records it. Touches
    # never end it. The bar touching the floor ("drop") always ends the episode.
    contact_ends_episode: bool = True
    collision_speed: float = 0.15  # m/s
    collision_duration: float = 1.0  # s
    contact_gap: float = 0.03  # s

    # --- observation (spec v3 section 4) ------------------------------------------------------
    # Gaussian noise on the wrist wrench the robot senses (per axis, drawn every decision); the
    # detach rule uses the true wrench. 0 = no noise.
    wrist_noise_force: float = 0.5  # N
    wrist_noise_moment: float = 0.05  # N·m
    # The reference observation lists only obstacles whose nearest surface is within this many
    # metres of the robot's own base centre (outer walls included). None = no limit. A tuple
    # gives each robot its own range (robot 0, robot 1; a training option, not the spec). 0 =
    # blind: no obstacle at all, walls within 4 m (obs.py BLIND_WALL_RANGE).
    obstacle_range: float | tuple[float, float] | None = 4.0

    # --- geometry of the world --------------------------------------------------------------------
    arena: tuple[float, float] = (14.0, 10.0)
    obstacle_height: float = 1.0  # walls and obstacles, so the bar at 0.6 m hits them
    gravity: float = 9.81

    def __post_init__(self) -> None:
        if self.twist_mode not in TWIST_MODES:
            raise ValueError(f"twist_mode must be one of {TWIST_MODES}, got {self.twist_mode!r}")

    # --- derived numbers -------------------------------------------------------------------------
    @property
    def rigid_servo(self) -> bool:
        return self.twist_mode == "rigid"

    @property
    def yaw_rate_cap(self) -> float:
        """rad/s. "rigid": the bar turn the grasp-speed cap allows."""
        return self.max_speed / self.grasp_offset if self.rigid_servo else self.max_yaw_rate

    @property
    def yaw_accel_cap(self) -> float:
        return self.max_accel / self.grasp_offset if self.rigid_servo else self.max_yaw_accel

    @property
    def wrist_rot_k(self) -> tuple[float, float, float]:
        """Rotational stiffness about (bar long axis, across, vertical) for this twist mode."""
        if self.rigid_servo:
            return self.wrist_rot_k_1x
        k = tuple(s * self.stiff_rot_scale for s in self.wrist_rot_k_1x)
        return (k[0], k[1], self.free_yaw_k) if self.twist_mode == "free_yaw" else k

    @property
    def wrist_rot_d(self) -> tuple[float, float, float]:
        if self.rigid_servo:
            return self.wrist_rot_d_1x
        r = self.stiff_rot_scale**0.5
        d = tuple(v * r for v in self.wrist_rot_d_1x)
        return (d[0], d[1], self.free_yaw_d) if self.twist_mode == "free_yaw" else d

    @property
    def decision_dt(self) -> float:
        return self.physics_dt * self.physics_steps_per_decision

    @property
    def physics_dt(self) -> float:
        return self.substep * self.substeps_per_physics_step

    @property
    def detach_substeps(self) -> int:
        return round(self.detach_time / self.substep)

    @property
    def wrist_body_mass(self) -> float:
        """Mass of each of the two small wrist bodies (kg). MuJoCo integrates joint stiffness
        explicitly, so a light body on a stiff joint blows up; stable when m >= 4 k dt^2 with k the
        stiffest joint on it (each translational stage is 2x the wrist stiffness, see model.py)."""
        return max(0.02, 4 * 2 * max(self.wrist_k) * self.substep**2)

    @property
    def wrist_body_inertia(self) -> float:
        """Same rule for rotation: I >= 4 k_rot dt^2 (kg·m^2)."""
        return max(2e-5, 4 * max(self.wrist_rot_k) * self.substep**2)

    @property
    def base_yaw_inertia(self) -> float:
        return self.base_mass * (self.base_length**2 + self.base_width**2) / 12

    @property
    def rest_force(self) -> float:
        """Each wrist's resting load: half the bar's weight (N)."""
        return self.bar_mass * self.gravity / 2

    @property
    def pair_half_extent(self) -> tuple[float, float]:
        """Half-size of the rectangle that holds both bases and the bar at reset (along, across)."""
        return (self.grasp_offset + self.base_length / 2, max(self.base_width, self.bar_width) / 2)
