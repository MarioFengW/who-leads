"""TidyCarryEnv: two TidyBot-sized robots carry a bar to a goal past obstacles.

One `step` = one decision (25 Hz) = 2 physics steps of 20 ms = 20 MuJoCo substeps of 2 ms.

Actions, shape (2, 3) in [-1, 1], row i = robot i (robot 0 holds the bar's minus end):
(vx, vy, turn) in robot i's bar frame (x along the bar toward the partner, y to its left).
(vx, vy) * max_speed is the bar velocity robot i asks for; turn * yaw_rate_cap is the bar yaw rate
(counter-clockwise) it asks for, about the bar centre. Each robot turns that into its own grasp
velocity (bar velocity + yaw rate x lever from the bar centre to its grasp) and base yaw rate, and
a velocity servo on its base tracks them. Each robot uses only its own action; nothing is shared.

Servo, run every 2 ms substep for each base:
1. target (once per 20 ms physics step): grasp velocity v and yaw rate w as above. If |v| exceeds
   max_speed it is scaled down to max_speed; in the "rigid" twist mode w is scaled by the same
   factor.
2. command ramp: the command moves toward the target by at most max_accel * dt (xy, as a vector)
   and yaw_accel_cap * dt (yaw); in "rigid" mode both use one common fraction of the step.
3. effort: xy force = servo_gain * (command - velocity), norm capped at push_cap;
   yaw torque = yaw_gain * (yaw command - yaw rate), capped at +-yaw_torque_cap.

Outcomes (episode ends at the first one):
- "detach": a wrist's |F| > detach_force or |M| > detach_moment on detach_time / substep (= 10)
  consecutive substeps (wrenches from MuJoCo force/torque sensors read after every substep), or
  the wrist's yaw (base vs bar, about the vertical axis) beyond +-yaw_limit: the arm is at the end
  of its reach.
- "drop": the bar touches the floor (always ends the episode).
- "collision" (spec v3 section 5): a contact (a base or the bar touching a wall or obstacle, or the
  two bases touching; one pair of bodies; breaks up to contact_gap = 30 ms are MuJoCo contact
  chatter within one physical contact, a longer break ends it) whose closing speed along the
  contact normal at onset (before the contact solver acts) is >= collision_speed, or that lasts
  longer than collision_duration. Every re-touch, even within a contact, gets the speed check;
  a body that leaves for longer than contact_gap and comes back starts a new contact.
  Ends the episode if Params.contact_ends_episode (default True, the evaluation rule); with False
  (a training choice) it is only recorded. Any other contact is a "touch": recorded, never fatal.
  info["bumped"] / info["bump_decisions"] count decisions with any contact; info["touch_count"],
  ["collision_count"] and ["contact_time"] summarise the episode.
- "success": the bar is held stopped at the goal for success_hold seconds: at the end of each
  decision its centre is within success_radius of the goal (xy) and its centre's xy speed is at
  most success_speed (0.05 m/s); every decision that meets both adds decision_dt to the hold, any
  decision that misses either resets it.
- "timeout": the scene's time limit is reached (returned as truncated).

Time is counted in MuJoCo substeps actually integrated. An episode that ends inside a decision
(detach, drop or collision stop at the substep where they happen) reports that true end time in
`info["time"]`, its last replay frame and `info["step_dt"]` (the duration of this decision).

Reward: always 0.0. Rewards are not shared between team members (spec); build yours from `info`.
"""

from __future__ import annotations

import math

import mujoco
import numpy as np

from who_leads.envs.tidycarry.model import ROBOT_NAMES, build_xml
from who_leads.envs.tidycarry.obs import ObsSpace, observe_all, observe_raw
from who_leads.envs.tidycarry.params import Params
from who_leads.envs.tidycarry.scene import TEST_SEED_BASE, Scene, scene_from_seed

OUTCOMES = ("success", "detach", "drop", "collision", "timeout")


class TidyCarryEnv:
    def __init__(self, task: str = "T1", params: Params | None = None, seed: int | None = None,
                 record: bool = False):
        self.task = task
        self.params = params or Params()
        self.record = record
        self._rng = np.random.default_rng(seed)
        self._model_key = None
        self.model: mujoco.MjModel | None = None
        self.data: mujoco.MjData | None = None
        self.scene: Scene | None = None
        self.outcome: str | None = None
        self.frames: list[dict] = []
        self.substep_hook = None  # callable(env) run before every mj_step (used by probe.py)
        self.obs_space: ObsSpace | None = None
        self._native = None  # native.Library after use_native(): the substep loop runs in C
        self._stepper = None  # native.Stepper of the current model

    def use_native(self) -> None:
        """Run the substep loop of `_physics_step` in C from now on (native.py: built on first
        use; the same numbers to the last bit). Raises native.NativeUnavailable when the library
        cannot be built or fails its checks; the env then keeps its Python loop. A substep_hook
        (probe.py) always uses the Python loop."""
        from who_leads.envs.tidycarry import native

        self._native = native.load()
        self._stepper = None

    def __getstate__(self) -> dict:
        """For copy.deepcopy and pickle: without what belongs to this very object (the C loop's
        handles hold this env's memory addresses)."""
        state = self.__dict__.copy()
        state["_stepper"] = None
        state["_native"] = self._native is not None  # the copy loads the library itself
        return state

    def __setstate__(self, state: dict) -> None:
        native = state.pop("_native", False)
        self.__dict__.update(state)
        self._native = None
        if self.__dict__.get("data") is not None:
            self._bind_views()  # views of the copy's own data, not copies of the original's
        if native:
            self.use_native()

    # ------------------------------------------------------------------------------------------
    # model and reset
    # ------------------------------------------------------------------------------------------
    def prebuild(self, scene: Scene) -> tuple:
        """The slow part of `reset(scene=scene)`, done ahead of time (train_ppo
        --prefetch-models): the compiled MuJoCo model of the scene and its data. Pass the result
        as `reset(scene=scene, built=...)`. reset uses it only if it was compiled from the same
        model description as it would compile now (the XML of this scene with the env's Params at
        that moment), so the model is the same either way."""
        xml = build_xml(scene, self.params)
        m = mujoco.MjModel.from_xml_string(xml)
        return xml, m, mujoco.MjData(m)

    def _load_model(self, scene: Scene, built: tuple | None = None) -> None:
        key = (scene.arena, scene.walls, scene.obstacles)
        if key == self._model_key:
            return
        xml = build_xml(scene, self.params)
        if built is not None and built[0] == xml:
            m, d = built[1], built[2]
        else:
            m = mujoco.MjModel.from_xml_string(xml)
            d = mujoco.MjData(m)
        self.model, self.data, self._model_key = m, d, key
        self._stepper = None  # the C loop's handle belongs to the old model

        def qadr(name):
            return int(m.jnt_qposadr[m.joint(name).id])

        def vadr(name):
            return int(m.jnt_dofadr[m.joint(name).id])

        self._base_q = [[qadr(f"{n}_{a}") for a in ("x", "y", "yaw")] for n in ROBOT_NAMES]
        self._base_v = [[vadr(f"{n}_{a}") for a in ("x", "y", "yaw")] for n in ROBOT_NAMES]
        self._base_q_idx = np.array(self._base_q)
        self._base_v_idx = np.array(self._base_v)
        self._wrist_z = [(qadr(f"{n}_tz1"), qadr(f"{n}_tz2")) for n in ROBOT_NAMES]
        self._bar_q = qadr("bar_free")
        self._bar_v = vadr("bar_free")
        self._bar_body = m.body("bar").id
        self._wrist_site = [m.site(f"{n}_wrist_site").id for n in ROBOT_NAMES]
        self._sensor = [(int(m.sensor_adr[m.sensor(f"{n}_force").id]),
                         int(m.sensor_adr[m.sensor(f"{n}_torque").id])) for n in ROBOT_NAMES]
        self._wrist_rz = [qadr(f"{n}_rz") for n in ROBOT_NAMES]
        self._floor = m.geom("floor").id
        self._geom_body = m.geom_bodyid.copy()
        self._jacp = np.zeros((3, m.nv))
        self._qvel_pre = np.zeros(m.nv)
        self._geom_label = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or ""
                            for g in range(m.ngeom)]
        for n in ROBOT_NAMES:
            self._geom_label[m.geom(f"{n}_base").id] = n
        self._bind_views()

    def _bind_views(self) -> None:
        """Views into this env's MjData arrays (the same memory, shapes and strides as slicing
        them at each use)."""
        d = self.data
        bq, bv = self._bar_q, self._bar_v
        self._qpos, self._qvel = d.qpos, d.qvel
        self._bar_pos_view, self._bar_quat_view = d.qpos[bq:bq + 3], d.qpos[bq + 3:bq + 7]
        self._bar_vel_view, self._bar_angvel_view = d.qvel[bv:bv + 6], d.qvel[bv + 3:bv + 6]
        self._wrench_views = [(d.site_xmat[self._wrist_site[i]].reshape(3, 3),
                               d.sensordata[af:af + 3], d.sensordata[am:am + 3])
                              for i, (af, am) in enumerate(self._sensor)]

    def reset(self, seed: int | None = None, scene: Scene | None = None,
              built: tuple | None = None):
        """Start an episode on `scene`, or on the scene drawn from `seed` (same seed -> same scene
        and, with the same actions, the same trajectory). Returns (obs, info). `built`: the
        result of `prebuild(scene)`, to skip the model build (the same model)."""
        if scene is None:
            if seed is None:
                seed = int(self._rng.integers(0, TEST_SEED_BASE))
            scene = scene_from_seed(self.task, seed, self.params)
        self.scene = scene
        self._load_model(scene, built)
        p, m, d = self.params, self.model, self.data
        mujoco.mj_resetData(m, d)
        cx, cy = scene.start_center
        yaw = scene.start_yaw
        sag = p.rest_force / p.wrist_k[2]  # each wrist's resting z stretch, split over 2 stages
        d.qpos[self._bar_q:self._bar_q + 7] = (cx, cy, p.grasp_height - sag,
                                               math.cos(yaw / 2), 0, 0, math.sin(yaw / 2))
        for i in range(2):
            side = -1 if i == 0 else 1
            qx, qy, qyaw = self._base_q[i]
            d.qpos[qx] = cx + side * p.grasp_offset * math.cos(yaw)
            d.qpos[qy] = cy + side * p.grasp_offset * math.sin(yaw)
            d.qpos[qyaw] = yaw + (math.pi if i == 1 else 0.0)  # both robots face the partner
            for a in self._wrist_z[i]:
                d.qpos[a] = -sag / 2
        # a scene may start the pair already moving (scripts/tidycarry/scenes.py goal-approach):
        # the bar and both bases get the same horizontal velocity, and the servos command it
        v0 = scene.meta.get("start_velocity") if scene.meta else None
        if v0 is not None:
            d.qvel[self._bar_v:self._bar_v + 2] = v0
            for i in range(2):
                d.qvel[self._base_v[i][0]], d.qvel[self._base_v[i][1]] = v0
        mujoco.mj_forward(m, d)
        self.obs_space = ObsSpace.from_scene(scene)
        self._commands = [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
        self._targets = [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
        if v0 is not None:  # else the servos would brake from the start velocity at once
            self._commands = [[float(v0[0]), float(v0[1]), 0.0] for _ in range(2)]
            self._targets = [[float(v0[0]), float(v0[1]), 0.0] for _ in range(2)]
        self._above = [[0, 0], [0, 0]]  # consecutive substeps above the force / moment limit
        self._norms = [[0.0, 0.0], [0.0, 0.0]]
        self._read_norms()
        self.decisions = 0
        self.physics_steps = 0  # physics steps started (the last one may stop early)
        self.substeps = 0  # MuJoCo substeps integrated; the clock
        self.step_dt = 0.0  # seconds integrated by the last decision
        self.bump_decisions = 0  # decisions with any contact
        self._contacts: dict[tuple[str, str], dict] = {}  # contacts touching at the last substep
        self._touched = False  # any contact during the current decision
        self.touch_count = 0
        self.collision_count = 0
        self._closed_contact_time = 0.0
        self._step_events: list[dict] = []  # structured events of the current physics step
        self._noise_rng = (np.random.default_rng([int(scene.seed), 977]) if scene.seed is not None
                           else np.random.default_rng(self._rng.integers(2**63)))
        self._draw_noise()
        self._in_goal_s = 0.0
        self.outcome = None
        self.frames = [self._frame([])] if self.record else []
        raw = self.raw_state()
        return self.observe(raw), self._info([], np.zeros((2, 2)), raw, False)

    # ------------------------------------------------------------------------------------------
    # stepping
    # ------------------------------------------------------------------------------------------
    def step(self, actions):
        """Advance one decision. Returns (obs, reward, terminated, truncated, info)."""
        if self.scene is None or self.outcome is not None:
            raise RuntimeError("call reset() before step() (and after an episode ends)")
        a = np.asarray(actions, dtype=np.float64)
        rows = a.tolist() if a.shape == (2, 3) else None
        isfinite = math.isfinite
        if rows is None or not all(isfinite(v) for row in rows for v in row):
            raise ValueError("actions must be a finite (2, 3) array")
        # np.clip, element by element (finite values: max then min, -0.0 kept)
        a = [[min(max(v, -1.0), 1.0) for v in row] for row in rows]
        p = self.params
        events: list[str] = []
        peak = np.zeros((2, 2))
        substeps_before = self.substeps
        self._touched = False
        for _ in range(p.physics_steps_per_decision):
            self._set_targets(a)
            self._step_events = []
            if self._native is not None and self.substep_hook is None:
                step_events = self._physics_step_native(peak)
            else:
                step_events = self._physics_step(peak)
            self.physics_steps += 1
            events += step_events
            if self.record:
                self.frames.append(self._frame(self._step_events))
            if self.outcome is not None:
                break
        self.decisions += 1
        self.step_dt = (self.substeps - substeps_before) * p.substep
        bumped = self._touched
        self.bump_decisions += bumped
        if self.outcome is None:
            gx, gy = self.scene.goal
            qpos, qvel = self._qpos, self._qvel  # (views of self.data's arrays)
            bx, by = qpos[self._bar_q], qpos[self._bar_q + 1]
            inside = (bx - gx) ** 2 + (by - gy) ** 2 <= p.success_radius**2
            vx, vy = qvel[self._bar_v], qvel[self._bar_v + 1]
            stopped = vx * vx + vy * vy <= p.success_speed**2
            self._in_goal_s = self._in_goal_s + p.decision_dt if inside and stopped else 0.0
            if self._in_goal_s >= p.success_hold - 1e-9:
                self.outcome = "success"
            elif self.time >= self.scene.time_limit_s - 1e-9:
                self.outcome = "timeout"
            if self.outcome is not None:
                events.append(self.outcome)
        self._draw_noise()
        terminated = self.outcome in ("success", "detach", "drop", "collision")
        truncated = self.outcome == "timeout"
        raw = self.raw_state()
        # observe(raw) by the faster route to the same bits (obs.observe_raw)
        return (observe_raw(raw, self.obs_space, self.params), 0.0, terminated, truncated,
                self._info(events, peak, raw, bumped))

    def _set_targets(self, actions) -> None:
        """Turn each robot's (vx, vy, turn) into its grasp velocity and yaw-rate targets."""
        p = self.params
        # qpos as Python floats: the same double arithmetic as on numpy float64 scalars
        q = self._qpos.tolist()
        bq = self._bar_q
        qw, qx_, qy_, qz = q[bq + 3:bq + 7]  # bar_yaw(), inline
        bar_yaw = math.atan2(2 * (qw * qz + qx_ * qy_), 1 - 2 * (qy_ * qy_ + qz * qz))
        bx, by = q[bq], q[bq + 1]
        max_speed, yaw_rate_cap, rigid = p.max_speed, p.yaw_rate_cap, p.rigid_servo
        f64 = np.float64  # vx, vy stay numpy float64 as before (lx, ly were numpy scalars)
        for i in range(2):
            ax, ay, turn = actions[i]
            th = bar_yaw + (math.pi if i == 1 else 0.0)
            c, s = math.cos(th), math.sin(th)
            w = turn * yaw_rate_cap
            qx, qy, _ = self._base_q[i]
            lx, ly = q[qx] - bx, q[qy] - by
            vx = max_speed * (ax * c - ay * s) - w * ly
            vy = max_speed * (ax * s + ay * c) + w * lx
            speed = math.hypot(vx, vy)
            if speed > max_speed:
                k = max_speed / speed
                vx, vy = vx * k, vy * k
                if rigid:
                    w *= k
            self._targets[i] = [f64(vx), f64(vy), w]

    def _physics_step(self, peak: np.ndarray) -> list[str]:
        """Run one 20 ms physics step substep by substep; stop early at an outcome.
        Plain-float Python on purpose: for (2, 3)-sized numbers it is faster than numpy."""
        p, m, d = self.params, self.model, self.data
        qvel, qfrc, sensordata = d.qvel, d.qfrc_applied, d.sensordata
        dt = p.substep
        lin_step, yaw_step = p.max_accel * dt, p.yaw_accel_cap * dt
        gain, cap, ygain, ycap = p.servo_gain, p.push_cap, p.yaw_gain, p.yaw_torque_cap
        rigid = p.rigid_servo
        limit_f, limit_m, need = p.detach_force, p.detach_moment, p.detach_substeps
        yaw_limit, rz, qpos = p.yaw_limit, self._wrist_rz, d.qpos
        commands, targets, base_v, above, sensor = (self._commands, self._targets, self._base_v,
                                                    self._above, self._sensor)
        events: list[str] = []
        for _ in range(p.substeps_per_physics_step):
            vel = qvel.tolist()
            for i in range(2):
                cmd, tgt = commands[i], targets[i]
                dx, dy, dw = tgt[0] - cmd[0], tgt[1] - cmd[1], tgt[2] - cmd[2]
                lin = math.hypot(dx, dy)
                if rigid:  # one common fraction for the linear and yaw ramps
                    f = lin_step / lin if lin > lin_step else 1.0
                    if abs(dw) * f > yaw_step:
                        f = yaw_step / abs(dw)
                    cmd[0] += f * dx
                    cmd[1] += f * dy
                    cmd[2] += f * dw
                else:
                    f = lin_step / lin if lin > lin_step else 1.0
                    cmd[0] += f * dx
                    cmd[1] += f * dy
                    cmd[2] += max(-yaw_step, min(yaw_step, dw))
                vx, vy, vw = base_v[i]
                ex, ey = gain * (cmd[0] - vel[vx]), gain * (cmd[1] - vel[vy])
                n = math.hypot(ex, ey)
                if n > cap:
                    ex, ey = ex * cap / n, ey * cap / n
                qfrc[vx] = ex
                qfrc[vy] = ey
                qfrc[vw] = max(-ycap, min(ycap, ygain * (cmd[2] - vel[vw])))
            if self.substep_hook is not None:
                self.substep_hook(self)
            # the velocity the contact solver will see: contact onsets are judged on it, since
            # qvel after mj_step already holds the solver's impulse
            self._qvel_pre[:] = qvel
            mujoco.mj_step(m, d)
            self.substeps += 1
            # wrist wrench norms; MuJoCo computes the sensors inside mj_step, before integrating,
            # so they describe the state at the start of this substep
            sd = sensordata.tolist()
            detach = False
            for i in range(2):
                af, am = sensor[i]
                nf = math.sqrt(sd[af] ** 2 + sd[af + 1] ** 2 + sd[af + 2] ** 2)
                nm = math.sqrt(sd[am] ** 2 + sd[am + 1] ** 2 + sd[am + 2] ** 2)
                self._norms[i] = [nf, nm]
                a = above[i]
                a[0] = a[0] + 1 if nf > limit_f else 0
                a[1] = a[1] + 1 if nm > limit_m else 0
                if nf > peak[i, 0]:
                    peak[i, 0] = nf
                if nm > peak[i, 1]:
                    peak[i, 1] = nm
                reason = ("force" if a[0] >= need else "moment" if a[1] >= need
                          else "arm_limit" if yaw_limit is not None
                          and abs(qpos[rz[i]]) > yaw_limit else None)
                if reason:
                    detach = True
                    events.append(f"detach:{ROBOT_NAMES[i]}")
                    self._step_events.append({"type": "detach", "body": ROBOT_NAMES[i],
                                              "reason": reason})
            if d.ncon or self._contacts:
                contact_events = self._track_contacts()
                events += contact_events
                if self.outcome is None:
                    if "drop" in contact_events:
                        self.outcome = "drop"
                    elif p.contact_ends_episode and any(e.startswith("collision")
                                                        for e in contact_events):
                        self.outcome = "collision"
            if detach and self.outcome is None:
                self.outcome = "detach"
            if self.outcome is not None:
                break
        return _unique(events)

    def _physics_step_native(self, peak: np.ndarray) -> list[str]:
        """`_physics_step` with the substep loop in C (tidystep.c, the same arithmetic in the same
        order): C runs substeps until one needs Python (a grip lets go, a contact exists, or a
        contact is open and must be tracked after every substep), Python does that substep's
        events and contacts exactly as `_physics_step` does, and C goes on."""
        p, d = self.params, self.data
        nat = self._stepper
        if nat is None:
            from who_leads.envs.tidycarry.native import Stepper

            nat = self._stepper = Stepper(self._native, self)
        if nat.params is not p:
            nat.set_params(p)
        st, ints = nat.state, nat.ints
        st[0:3], st[3:6] = self._commands
        st[6:9], st[9:12] = self._targets
        st[16:20] = peak.reshape(4)
        ints[0:2], ints[2:4] = self._above
        run, args = nat.run, (nat.step, nat.model, nat.data, nat.const_ref, nat.state_ref,
                              nat.ints_ref, nat.qvel_pre_ref)
        on_error = nat.lib.error_slot
        events: list[str] = []
        left = p.substeps_per_physics_step
        while left:
            done = run(*args, left, 1 if self._contacts else 0, on_error)
            if done < 0:  # what the Python loop raises: a MuJoCo error, a reading too large
                nat.lib.raise_for(done)
            left -= done
            self.substeps += done
            detach = False
            if ints[4] or ints[5]:
                for i in range(2):
                    reason = ("force", "moment", "arm_limit")[ints[4 + i] - 1] if ints[4 + i] \
                        else None
                    if reason:
                        detach = True
                        events.append(f"detach:{ROBOT_NAMES[i]}")
                        self._step_events.append({"type": "detach", "body": ROBOT_NAMES[i],
                                                  "reason": reason})
            if d.ncon or self._contacts:
                contact_events = self._track_contacts()
                events += contact_events
                if self.outcome is None:
                    if "drop" in contact_events:
                        self.outcome = "drop"
                    elif p.contact_ends_episode and any(e.startswith("collision")
                                                        for e in contact_events):
                        self.outcome = "collision"
            if detach and self.outcome is None:
                self.outcome = "detach"
            if self.outcome is not None:
                break
        values = st.tolist()
        self._commands = [values[0:3], values[3:6]]
        self._norms = [values[12:14], values[14:16]]
        peak[0], peak[1] = values[16:18], values[18:20]
        counts = ints.tolist()
        self._above = [counts[0:2], counts[2:4]]
        return _unique(events)

    def _read_norms(self) -> None:
        sd = self.data.sensordata
        for i, (af, am) in enumerate(self._sensor):
            self._norms[i] = [float(np.linalg.norm(sd[af:af + 3])),
                              float(np.linalg.norm(sd[am:am + 3]))]

    def _track_contacts(self) -> list[str]:
        """Classify contacts (spec v3 section 5); called after every substep with a contact or an
        open one. Only event pairs can touch (see model.py). A contact is one body pair touching,
        breaks up to contact_gap bridged (chatter: sliding along a wall breaks contact for up to
        22 ms at a time); a longer break ends it. Its duration is wall time from the first to the
        last touching substep. Returns new events as strings: "drop", "touch:<a>/<b>" at a
        contact's onset, "collision:<a>/<b>" when a contact becomes a collision (a fast onset or
        re-touch, or once it has lasted collision_duration)."""
        p, d = self.params, self.data
        now, dt = self.time, p.substep
        active: dict[tuple[str, str], list[int]] = {}
        events: list[str] = []
        for k in range(d.ncon):
            g1, g2 = d.contact.geom[k]
            if self._floor in (g1, g2):
                if "drop" not in events:
                    events.append("drop")
                    self._step_events.append({"type": "drop", "body": "bar", "with": "floor"})
                continue
            pair = tuple(sorted((self._geom_label[g1], self._geom_label[g2])))
            active.setdefault(pair, []).append(k)
        for pair, c in list(self._contacts.items()):
            if pair not in active:
                c["touching"] = False
                if now - c["last"] > p.contact_gap + 1e-9:  # a real break: the contact is over
                    self._closed_contact_time += c["last"] - c["start"]
                    del self._contacts[pair]
        if active:
            self._touched = True
        for pair, ks in active.items():
            c = self._contacts.get(pair)
            body, other = _mover_first(pair)
            fresh = c is None or not c["touching"]
            vn = max(self._normal_speed(k) for k in ks) if fresh else 0.0
            if c is None:
                kind = "collision" if vn >= p.collision_speed else "touch"
                self._contacts[pair] = {"start": now - dt, "last": now, "kind": kind,
                                        "touching": True}
                if kind == "touch":
                    self.touch_count += 1
                else:
                    self.collision_count += 1
                events.append(f"{kind}:{pair[0]}/{pair[1]}")
                self._step_events.append({"type": kind, "body": body, "with": other,
                                          "v_n": round(vn, 4)})
                continue
            c["last"], c["touching"] = now, True
            if c["kind"] == "touch" and (vn >= p.collision_speed
                                         or now - c["start"] > p.collision_duration + 1e-9):
                c["kind"] = "collision"
                self.collision_count += 1
                events.append(f"collision:{pair[0]}/{pair[1]}")
                ev = {"type": "collision", "body": body, "with": other}
                ev.update({"v_n": round(vn, 4)} if vn >= p.collision_speed
                          else {"duration": round(now - c["start"], 3)})
                self._step_events.append(ev)
        return events

    @property
    def contact_time(self) -> float:
        """Seconds of contact so far: the summed durations of all contacts (closed and open)."""
        return self._closed_contact_time + sum(c["last"] - c["start"]
                                               for c in self._contacts.values())

    def _normal_speed(self, k: int) -> float:
        """Closing speed along contact k's normal at its point (m/s), from the velocity before the
        substep's solve (contact geometry and Jacobians are from the same pre-step state). The
        normal points from geom1 to geom2, so (v1 - v2) . n > 0 is approach; separating gives 0."""
        m, d = self.model, self.data
        con = d.contact[k]
        v = np.zeros(3)
        for sign, g in ((1.0, con.geom1), (-1.0, con.geom2)):
            b = int(self._geom_body[g])
            if b == 0:
                continue
            mujoco.mj_jac(m, d, self._jacp, None, con.pos, b)
            v += sign * (self._jacp @ self._qvel_pre)
        return max(0.0, float(v @ con.frame[:3]))

    def _draw_noise(self) -> None:
        """Sensor noise on each wrist's wrench for the coming decision (spec v3 4.1)."""
        p = self.params
        self._noise = np.concatenate(
            (self._noise_rng.normal(0.0, 1.0, (2, 3)) * p.wrist_noise_force,
             self._noise_rng.normal(0.0, 1.0, (2, 3)) * p.wrist_noise_moment), axis=1)

    # ------------------------------------------------------------------------------------------
    # state
    # ------------------------------------------------------------------------------------------
    @property
    def time(self) -> float:
        """Seconds integrated since reset (substeps x substep, so an early stop counts exactly)."""
        return self.substeps * self.params.substep

    def bar_yaw(self) -> float:
        """Direction of the bar's long axis (minus -> plus end), from its current quaternion."""
        w, x, y, z = self._bar_quat_view.tolist()  # floats: the same arithmetic as float64 scalars
        return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))

    def bar_mat(self) -> np.ndarray:
        """Bar axes (columns: long, across, up) in world, from its current quaternion. (MuJoCo's
        xmat after mj_step still holds the state from before the last integration.)"""
        mat = np.empty(9)
        mujoco.mju_quat2Mat(mat, self._bar_quat_view)
        return mat.reshape(3, 3)

    def wrenches(self) -> np.ndarray:
        """(2, 6): force (N) and torque (N·m, about the grasp point) each wrist puts on the bar,
        world axes. At rest each is about (0, 0, 9.4, 0, 0, 0). Like all MuJoCo sensors, it is
        computed inside mj_step before integrating, i.e. it lags the positions by one 2 ms substep
        (the rotation into world axes uses the same instant)."""
        out = np.empty((2, 6))
        (r0, f0, m0), (r1, f1, m1) = self._wrench_views
        out[0, :3] = r0 @ f0
        out[0, 3:] = r0 @ m0
        out[1, :3] = r1 @ f1
        out[1, 3:] = r1 @ m1
        return out

    def raw_state(self) -> dict:
        """Everything the simulator knows, world frame, for building your own observation."""
        # (the views made in _load_model: the same memory, shapes and strides as slicing here)
        bar_mat = self.bar_mat()
        wrench = self.wrenches()  # once: nothing changes between the two reads it replaces
        return {
            "time": self.time,
            "time_limit": self.scene.time_limit_s,
            "robot_pose": self._qpos[self._base_q_idx],  # (2, 3): x, y, yaw
            "robot_vel": self._qvel[self._base_v_idx],  # (2, 3): vx, vy, yaw rate
            "bar_pos": self._bar_pos_view.copy(),
            "bar_quat": self._bar_quat_view.copy(),  # w, x, y, z
            "bar_mat": bar_mat,  # columns: long axis, across axis, up axis
            "bar_vel": self._bar_vel_view.copy(),  # linear (world), angular (bar frame, MuJoCo)
            "bar_angvel_world": bar_mat @ self._bar_angvel_view,
            "wrench": wrench,  # true wrench (the detach rule uses it)
            "wrench_sensed": wrench + self._noise,  # what the robot senses (spec v3 4.1)
            "goal": np.asarray(self.scene.goal, dtype=float),
        }

    def observe(self, raw: dict | None = None) -> np.ndarray:
        """Reference observation, shape (2, obs_dim) float32; see obs.py."""
        return observe_all(raw or self.raw_state(), self.obs_space, self.params)

    def _info(self, events: list[str], peak: np.ndarray, raw: dict, bumped: bool) -> dict:
        gx, gy = self.scene.goal
        bx, by, _ = raw["bar_pos"].tolist()  # floats: the same subtraction and hypot
        return {
            "outcome": self.outcome,
            "events": events,
            "bumped": bumped,  # any contact (touch or collision) during this decision
            "bump_decisions": self.bump_decisions,  # decisions with a contact so far
            "clean": self.bump_decisions == 0,  # no contact yet (clean success = success and clean)
            "touch_count": self.touch_count,  # touches begun so far
            "collision_count": self.collision_count,  # collisions so far (recorded or fatal)
            "contact_time": self.contact_time,  # s with any contact so far
            "time": self.time,
            "step_dt": self.step_dt,  # s this decision ran (< decision_dt if the episode ended)
            "decisions": self.decisions,
            "wrench": raw["wrench"],
            "wrench_norm": np.array(self._norms),  # (2, 2): |F|, |M| after the last substep
            "peak_wrench_norm": peak,  # (2, 2): max |F|, |M| over this decision's substeps
            "detach_limits": (self.params.detach_force, self.params.detach_moment),
            "bar_pos": raw["bar_pos"],
            "bar_quat": raw["bar_quat"],
            "bar_yaw": self.bar_yaw(),
            "bar_lin_vel": raw["bar_vel"][:3],
            "bar_ang_vel": raw["bar_angvel_world"],
            "robot_pose": raw["robot_pose"],
            "robot_vel": raw["robot_vel"],
            "goal_distance": math.hypot(bx - gx, by - gy),
            "time_in_goal": self._in_goal_s,  # seconds held stopped at the goal
            "scene": self.scene,
        }

    def _frame(self, events: list[str]) -> dict:
        d = self.data
        bq = self._bar_q
        return {
            "t": round(self.time, 6),
            "robots": [{"x": float(d.qpos[x]), "y": float(d.qpos[y]), "yaw": float(d.qpos[yaw])}
                       for x, y, yaw in self._base_q],
            "bar": {"pos": d.qpos[bq:bq + 3].tolist(), "quat": d.qpos[bq + 3:bq + 7].tolist()},
            "wrench": np.round(self.wrenches(), 4).tolist(),
            "events": list(events),
        }


def _unique(items: list[str]) -> list[str]:
    return list(dict.fromkeys(items))


_MOVERS = ("robot0", "robot1", "bar")


def _mover_first(pair: tuple[str, str]) -> tuple[str, str]:
    """(body, with) for a replay event: the moving body first (robot0 before robot1 before bar)."""
    a, b = pair
    ra = _MOVERS.index(a) if a in _MOVERS else 9
    rb = _MOVERS.index(b) if b in _MOVERS else 9
    return (a, b) if ra <= rb else (b, a)
