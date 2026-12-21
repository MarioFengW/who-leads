"""The per-decision speed work on the env's plumbing (observation, raw state, info, wrist noise,
servo targets; Lane._obs and Lane._guess_targets) changes no number. The code of commit c29999c is
kept here, unchanged, as the reference: `_old_robot_view`, `_old_observe_views`, `_old_scale`,
`_old_distances` (ObsSpace.distances), and in `_OldEnv` the env's `step`, `_set_targets`,
`_draw_noise`, `bar_yaw`, `bar_mat`, `wrenches`, `raw_state`, `observe` and `_info`; `_old_obs` and
`_old_guess_targets` of lanes.py. The physics (`_physics_step`, `_physics_step_native`,
`_track_contacts`) is shared: it did not change.

Old and new run side by side on the same scenes and actions; every decision's observation, info
entry, raw_state() entry, wrist noise, noise Generator state and servo targets must be the same to
the last bit (types, dtypes and shapes included), and the returned arrays must share memory with
the same things as before (none of them with live env state) and stay unchanged when the env steps
on or another returned array is written to."""

import contextlib
import copy
import dataclasses
import math
import sys
from pathlib import Path

import numpy as np
import pytest

from who_leads.envs.tidycarry import obs as obs_mod
from who_leads.envs.tidycarry.env import TidyCarryEnv
from who_leads.envs.tidycarry.mirror import ACTION_SIGN
from who_leads.envs.tidycarry.obs import (
    BLIND_WALL_RANGE,
    N_NEAREST,
    OBS_DIM,
    POS_SCALE,
    SLOT_SIZE,
    RobotView,
    observe,
    observe_all,
    observe_views,
    robot_view,
)
from who_leads.envs.tidycarry.params import Params
from who_leads.envs.tidycarry.scene import scene_from_seed

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts" / "tidycarry"))
import lanes  # noqa: E402
import train_ppo as tp  # noqa: E402

# -------------------------------------------------------------------------------------------------
# the old code (commit c29999c), unchanged
# -------------------------------------------------------------------------------------------------


def _old_distances(self, points: np.ndarray) -> np.ndarray:
    """ObsSpace.distances at c29999c."""
    local = (points[:, None] - self.center) * self.turn
    qx = np.abs(local.real) - self.inner[:, 0]
    qy = np.abs(local.imag) - self.inner[:, 1]
    outside = np.hypot(np.maximum(qx, 0.0), np.maximum(qy, 0.0))
    return outside + np.minimum(np.maximum(qx, qy), 0.0) - self.rounding


def _old_robot_view(raw: dict, i: int) -> RobotView:
    bar_mat = raw["bar_mat"] if i == 0 else raw["bar_mat"] * np.array((-1.0, -1.0, 1.0))
    return RobotView(
        pose=raw["robot_pose"][i],
        vel=raw["robot_vel"][i],
        wrench=raw.get("wrench_sensed", raw["wrench"])[i],
        bar_pos=raw["bar_pos"],
        bar_mat=bar_mat,
        bar_lin_vel=raw["bar_vel"][:3],
        bar_ang_vel=raw["bar_angvel_world"],
        goal=raw["goal"],
    )


def _old_observe_views(views, space, params, seats=None) -> np.ndarray:
    p = params
    k = len(views)
    grasp_z = p.grasp_height
    # one row per view: own pose, then the nine 3-vectors that are turned into the own frame
    rows = np.array([np.concatenate((
        v.pose,
        (v.vel[0], v.vel[1], 0.0),
        (v.bar_pos[0] - v.pose[0], v.bar_pos[1] - v.pose[1], v.bar_pos[2] - grasp_z),
        v.bar_mat[:, 0], v.bar_mat[:, 2], v.bar_lin_vel, v.bar_ang_vel, v.wrench,
        (v.goal[0] - v.pose[0], v.goal[1] - v.pose[1], 0.0),
    )) for v in views])
    vecs = rows[:, 3:].reshape(k, 9, 3) / _old_scale(p)[:, None]
    turn = np.exp(-1j * rows[:, 2:3])  # (k, 1): world -> own frame
    xy = (vecs[..., 0] + 1j * vecs[..., 1]) * turn  # (k, 9)
    local = np.stack((xy.real, xy.imag, vecs[..., 2]), axis=-1).reshape(k, 27)
    local[:, 2] = [v.vel[2] / p.max_yaw_rate for v in views]  # own yaw rate
    out = np.zeros((k, OBS_DIM), dtype=np.float32)
    out[:, 0] = turn.real[:, 0]
    out[:, 1] = -turn.imag[:, 0]
    out[:, 2:29] = local
    n = min(N_NEAREST, len(space.center))
    if n:
        own = rows[:, 0] + 1j * rows[:, 1]
        dist = _old_distances(space, own)
        r = p.obstacle_range
        if isinstance(r, tuple):  # one range per robot (train_ppo --sight-ranges / --sight-pairs)
            if seats is None or len(seats) != k or any(s not in (0, 1) for s in seats):
                raise ValueError(f"obstacle_range {r} is a pair: give each view's robot "
                                 f"(seats 0 or 1), got {seats}")
            r = np.array([[float(r[s])] for s in seats])
        blind = None
        if r is not None and np.any(np.asarray(r) == 0):  # blind rows (range 0, see the doc)
            rk = np.broadcast_to(np.asarray(r, float).reshape(-1, 1), (k, 1))
            blind = rk[:, 0] == 0
            dist[np.ix_(blind, np.arange(space.n_walls, len(space.center)))] = np.inf
            r = np.where(rk == 0, BLIND_WALL_RANGE, rk)
        nearest = np.argsort(dist, axis=1, kind="stable")[:, :n]  # (k, n)
        rel = (space.center[nearest] - own[:, None]) * turn / POS_SCALE
        f = space.features[nearest]  # (k, n, 5)
        rel2 = (f[..., 3] + 1j * f[..., 4]) * turn**2  # shape's 2 yaw relative to own yaw
        slots = np.stack((np.ones((k, n)), f[..., 0], rel.real, rel.imag, f[..., 1], f[..., 2],
                          rel2.real, rel2.imag), axis=-1)
        if r is not None:  # spec v3 4.2: beyond range -> empty slot (all zero)
            near = np.take_along_axis(dist, nearest, 1)
            slots *= (near <= r)[..., None]
            if blind is not None:  # a hidden obstacle's slot: exact zeros (no -0.0 left from its
                # numbers), as the empty slot of a scene without obstacles
                slots[blind] = np.where(np.isinf(near[blind])[..., None], 0.0, slots[blind])
        out[:, 29:29 + n * SLOT_SIZE] = slots.reshape(k, -1)
    return out


def _old_scale(p: Params) -> np.ndarray:
    return np.array((p.max_speed, 1.0, 1.0, 1.0, p.max_speed, p.max_yaw_rate,
                     p.detach_force, p.detach_moment, POS_SCALE))


def _old_observe_all(raw, space, params) -> np.ndarray:
    return _old_observe_views([_old_robot_view(raw, 0), _old_robot_view(raw, 1)], space, params,
                              (0, 1))


class _OldEnv(TidyCarryEnv):
    """The env with its step plumbing as at c29999c (the physics is inherited, unchanged)."""

    def step(self, actions):
        if self.scene is None or self.outcome is not None:
            raise RuntimeError("call reset() before step() (and after an episode ends)")
        a = np.asarray(actions, dtype=np.float64)
        if a.shape != (2, 3) or not np.isfinite(a).all():
            raise ValueError("actions must be a finite (2, 3) array")
        a = np.clip(a, -1.0, 1.0).tolist()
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
            bx, by = self.data.qpos[self._bar_q], self.data.qpos[self._bar_q + 1]
            inside = (bx - gx) ** 2 + (by - gy) ** 2 <= p.success_radius**2
            vx, vy = self.data.qvel[self._bar_v], self.data.qvel[self._bar_v + 1]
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
        return (self.observe(raw), 0.0, terminated, truncated,
                self._info(events, peak, raw, bumped))

    def _set_targets(self, actions) -> None:
        p, d = self.params, self.data
        bar_yaw = self.bar_yaw()
        bx, by = d.qpos[self._bar_q], d.qpos[self._bar_q + 1]
        for i in range(2):
            ax, ay, turn = actions[i]
            th = bar_yaw + (math.pi if i == 1 else 0.0)
            c, s = math.cos(th), math.sin(th)
            w = turn * p.yaw_rate_cap
            qx, qy, _ = self._base_q[i]
            lx, ly = d.qpos[qx] - bx, d.qpos[qy] - by
            vx = p.max_speed * (ax * c - ay * s) - w * ly
            vy = p.max_speed * (ax * s + ay * c) + w * lx
            speed = math.hypot(vx, vy)
            if speed > p.max_speed:
                k = p.max_speed / speed
                vx, vy = vx * k, vy * k
                if p.rigid_servo:
                    w *= k
            self._targets[i] = [vx, vy, w]

    def _draw_noise(self) -> None:
        p = self.params
        self._noise = np.concatenate(
            (self._noise_rng.normal(0.0, 1.0, (2, 3)) * p.wrist_noise_force,
             self._noise_rng.normal(0.0, 1.0, (2, 3)) * p.wrist_noise_moment), axis=1)

    def bar_yaw(self) -> float:
        w, x, y, z = self.data.qpos[self._bar_q + 3:self._bar_q + 7]
        return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))

    def bar_mat(self) -> np.ndarray:
        mat = np.empty(9)
        import mujoco

        mujoco.mju_quat2Mat(mat, self.data.qpos[self._bar_q + 3:self._bar_q + 7])
        return mat.reshape(3, 3)

    def wrenches(self) -> np.ndarray:
        out = np.empty((2, 6))
        sd = self.data.sensordata
        for i, (af, am) in enumerate(self._sensor):
            r = self.data.site_xmat[self._wrist_site[i]].reshape(3, 3)
            out[i, :3] = r @ sd[af:af + 3]
            out[i, 3:] = r @ sd[am:am + 3]
        return out

    def raw_state(self) -> dict:
        d = self.data
        bq, bv = self._bar_q, self._bar_v
        bar_mat = self.bar_mat()
        return {
            "time": self.time,
            "time_limit": self.scene.time_limit_s,
            "robot_pose": d.qpos[self._base_q_idx],  # (2, 3): x, y, yaw
            "robot_vel": d.qvel[self._base_v_idx],  # (2, 3): vx, vy, yaw rate
            "bar_pos": d.qpos[bq:bq + 3].copy(),
            "bar_quat": d.qpos[bq + 3:bq + 7].copy(),  # w, x, y, z
            "bar_mat": bar_mat,  # columns: long axis, across axis, up axis
            "bar_vel": d.qvel[bv:bv + 6].copy(),  # linear (world), angular (bar frame, MuJoCo)
            "bar_angvel_world": bar_mat @ d.qvel[bv + 3:bv + 6],
            "wrench": self.wrenches(),  # true wrench (the detach rule uses it)
            "wrench_sensed": self.wrenches() + self._noise,  # what the robot senses (spec v3 4.1)
            "goal": np.asarray(self.scene.goal, dtype=float),
        }

    def observe(self, raw: dict | None = None) -> np.ndarray:
        return _old_observe_all(raw or self.raw_state(), self.obs_space, self.params)

    def _info(self, events, peak, raw, bumped) -> dict:
        gx, gy = self.scene.goal
        bx, by = raw["bar_pos"][:2]
        return {
            "outcome": self.outcome,
            "events": events,
            "bumped": bumped,
            "bump_decisions": self.bump_decisions,
            "clean": self.bump_decisions == 0,
            "touch_count": self.touch_count,
            "collision_count": self.collision_count,
            "contact_time": self.contact_time,
            "time": self.time,
            "step_dt": self.step_dt,
            "decisions": self.decisions,
            "wrench": raw["wrench"],
            "wrench_norm": np.array(self._norms),
            "peak_wrench_norm": peak,
            "detach_limits": (self.params.detach_force, self.params.detach_moment),
            "bar_pos": raw["bar_pos"],
            "bar_quat": raw["bar_quat"],
            "bar_yaw": self.bar_yaw(),
            "bar_lin_vel": raw["bar_vel"][:3],
            "bar_ang_vel": raw["bar_angvel_world"],
            "robot_pose": raw["robot_pose"],
            "robot_vel": raw["robot_vel"],
            "goal_distance": math.hypot(bx - gx, by - gy),
            "time_in_goal": self._in_goal_s,
            "scene": self.scene,
        }


PARTNER_FRAME = np.array((-1.0, -1.0, 1.0), np.float32)


def _old_partner_in_my_frame(partner_act, mirrored=False):
    v = np.clip(partner_act, -1.0, 1.0) * PARTNER_FRAME
    return v * ACTION_SIGN if mirrored else v


def _old_obs(env, obs):
    left = 1.0 - env.time / env.scene.time_limit_s
    return np.concatenate((obs, np.full((2, 1), left, np.float32)), axis=1)


def _old_guess_targets(self, act):
    if self.partners:
        return _old_partner_in_my_frame(act[1 - self.seat])[None]
    return np.stack([_old_partner_in_my_frame(act[1 - i], self.flip == i) for i in range(2)])


# -------------------------------------------------------------------------------------------------
# comparison helpers
# -------------------------------------------------------------------------------------------------


def _same(a, b) -> bool:
    """Equal to the last bit, types included (arrays, numbers, records, None)."""
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        return (type(a) is type(b) and a.dtype == b.dtype and a.shape == b.shape
                and a.strides == b.strides and a.tobytes() == b.tobytes())
    if isinstance(a, (tuple, list)):
        return (type(a) is type(b) and len(a) == len(b)
                and all(_same(x, y) for x, y in zip(a, b, strict=True)))
    if isinstance(a, dict):
        return (type(a) is type(b) and list(a) == list(b)
                and all(_same(a[k], b[k]) for k in a))
    return type(a) is type(b) and repr(a) == repr(b)


def _live(env) -> dict:
    """The env's state arrays a returned array must not (or, where it did before, must) share."""
    d = env.data
    return {"qpos": d.qpos, "qvel": d.qvel, "sensordata": d.sensordata, "site_xmat": d.site_xmat,
            "xmat": d.xmat, "qfrc": d.qfrc_applied, "noise": env._noise}


def _sharing(arrays: dict, live: dict) -> list:
    """For each returned array: the other returned arrays and the live arrays it shares memory
    with, and whether it owns its data (a view of a fresh array is fine, as before)."""
    out = []
    names = [k for k, v in arrays.items() if isinstance(v, np.ndarray)]
    for k in names:
        a = arrays[k]
        out.append((k, a.flags.owndata, a.base is None,
                    tuple(j for j in names if j != k and np.shares_memory(a, arrays[j])),
                    tuple(j for j, v in live.items() if np.shares_memory(a, v))))
    return out


def _returned_arrays(obs, info, raw) -> dict:
    out = {"obs": obs}
    out.update({f"info.{k}": v for k, v in info.items() if isinstance(v, np.ndarray)})
    out.update({f"raw.{k}": v for k, v in raw.items() if isinstance(v, np.ndarray)})
    return out


def _actions(rng: np.random.Generator, t: int, kind: str, calm: bool = False) -> np.ndarray:
    """Random pushes (grips let go, contacts), a coordinated drive in one world direction (walls,
    posts, collisions), spinning (wrist yaw limit), standing still, out-of-range and -0.0 values.
    calm: stand still (the trip times out)."""
    phase = 3 if calm else (t // 40) % 5
    if phase == 0:
        a = rng.uniform(-1.6, 1.6, (2, 3))
    elif phase == 1:  # both push the bar the same way (robot 1's frame is turned by pi)
        d = rng.uniform(-1, 1, 3) if t % 40 == 0 else _actions.drive
        _actions.drive = d
        a = np.array([d, (-d[0], -d[1], d[2])]) + rng.normal(0, 0.02, (2, 3))
    elif phase == 2:
        a = np.array([[0.0, 0.0, 1.0], [-0.0, 0.0, 1.0]]) * (1 if (t // 200) % 2 else -1)
    elif phase == 3:
        a = np.zeros((2, 3))
        a[1, 0] = -0.0
    else:
        a = np.array([[1.0, 0.0, 0.0], [1.0, -0.0, 0.0]])  # a tug: detach
    if kind == "f32":
        return a.astype(np.float32)
    if kind == "list":
        return a.tolist()
    return a


_actions.drive = np.zeros(3)

# (task, layout, obstacle_range, wrist noise, contact_ends_episode, twist mode, native loop)
CONFIGS = [
    ("T1", "train", 4.0, True, True, "free_yaw", True),
    ("T4", "train", None, True, False, "rigid", True),
    ("T8", "train", (4.0, 1.5), False, True, "stiff", True),
    ("Maze", "train", (0, 4.0), True, False, "free_yaw", True),
    ("T1", "eval", 0, True, False, "free_yaw", True),
    ("T4", "eval", (4.0, 0.0), False, False, "free_yaw", False),
    ("T8", "eval", 0.0, True, True, "rigid", True),
    ("Maze", "eval", 4.0, False, True, "stiff", False),
    ("T8", "train", None, False, False, "free_yaw", True),
    ("Maze", "train", 0, True, True, "rigid", True),
    ("T1", "train", (math.inf, 0.0), True, False, "stiff", True),
    ("T4", "train", (1.5, 4.0), True, True, "free_yaw", True),
]
DECISIONS = 1750  # per config: 21,000 in all


def _env_pair(params: Params, native: bool):
    old, new = _OldEnv("T1", params), TidyCarryEnv("T1", params)
    if native:
        old.use_native()
        new.use_native()
    return old, new


def _check_step(old_out, new_out, old, new, t):
    (o1, r1, te1, tr1, i1), (o2, r2, te2, tr2, i2) = old_out, new_out
    assert _same(o1, o2), f"obs, decision {t}"
    assert _same((r1, te1, tr1), (r2, te2, tr2)), f"reward/ends, decision {t}"
    assert list(i1) == list(i2)
    for k in i1:
        if k == "scene":
            assert i1[k] is i2[k]
        else:
            assert _same(i1[k], i2[k]), f"info[{k!r}], decision {t}"
    assert _same(old._noise, new._noise), f"noise, decision {t}"
    assert old._noise_rng.bit_generator.state == new._noise_rng.bit_generator.state
    assert _same(old._targets, new._targets), f"targets, decision {t}"
    assert _same(old._commands, new._commands) and _same(old._norms, new._norms)


@pytest.mark.parametrize("cfg", CONFIGS, ids=lambda c: "-".join(map(str, c)))
def test_env_step_is_the_old_step(cfg):
    task, layout, rng_range, noise, ends, twist, native = cfg
    p = dataclasses.replace(Params(twist_mode=twist), obstacle_range=rng_range,
                            contact_ends_episode=ends,
                            wrist_noise_force=0.5 if noise else 0.0,
                            wrist_noise_moment=0.05 if noise else 0.0)
    old, new = _env_pair(p, native)
    rng = np.random.default_rng(CONFIGS.index(cfg))
    seed, t, outcomes, events = 0, 0, [], set()
    prev = None  # (returned objects, deep copies) of the decision before
    kinds = ("f64", "f32", "list")
    while t < DECISIONS:
        scene = dataclasses.replace(scene_from_seed(task, 1000 + seed, p, layout),
                                    time_limit_s=float(rng.choice([3.0, 6.0, 10.0])))
        seed += 1
        ro, rn = old.reset(scene=scene), new.reset(scene=scene)
        assert _same(ro[0], rn[0])
        assert list(ro[1]) == list(rn[1])
        assert all(_same(ro[1][k], rn[1][k]) for k in ro[1] if k != "scene")
        done = False
        while not done and t < DECISIONS:
            act = _actions(rng, t, kinds[t % 3], calm=seed % 4 == 0)
            out_o, out_n = old.step(act), new.step(copy.deepcopy(act))
            _check_step(out_o, out_n, old, new, t)
            # the public state readers, after the step
            raw_o, raw_n = old.raw_state(), new.raw_state()
            assert list(raw_o) == list(raw_n)
            for k in raw_o:
                assert _same(raw_o[k], raw_n[k]), f"raw_state()[{k!r}], decision {t}"
            assert _same(old.observe(), new.observe())
            assert _same(old.bar_yaw(), new.bar_yaw()) and _same(old.bar_mat(), new.bar_mat())
            assert _same(old.wrenches(), new.wrenches())
            # what the returned arrays share memory with: the same as before (every 5th decision:
            # np.shares_memory is slow)
            ret_o = _returned_arrays(out_o[0], out_o[4], raw_o)
            ret_n = _returned_arrays(out_n[0], out_n[4], raw_n)
            if t % 5 == 0:
                share = _sharing(ret_n, _live(new))
                assert _sharing(ret_o, _live(old)) == share, f"decision {t}"
                assert not any(s[4] for s in share)  # none is a view of live env state
            # the arrays returned one decision ago did not change when the env stepped on
            if prev is not None:
                for objs, keep in prev:
                    for k in keep:
                        assert _same(objs[k], keep[k]), f"{k} changed, decision {t}"
                    # writing to them changes nothing in the env (checked by the next decisions)
                    for v in objs.values():
                        v[...] = 1234.5
            prev = [(ret_o, copy.deepcopy(ret_o)), (ret_n, copy.deepcopy(ret_n))]
            info = out_n[4]
            events.update(e.split(":")[0] for e in info["events"])
            done = out_n[2] or out_n[3]
            if done:
                outcomes.append(info["outcome"])
            t += 1
    assert t == DECISIONS
    assert len(outcomes) >= 5, outcomes  # many trips (the endings: the test below)
    assert events & {"touch", "collision", "detach"}, events


def test_the_configs_meet_every_ending():
    """Across the configs (short runs of each): detaches, collisions and touches all happen, so
    the comparison above covers their decisions (checked separately to keep that test lean)."""
    seen = set()
    for cfg in CONFIGS[:6]:
        task, layout, r, noise, ends, twist, native = cfg
        p = dataclasses.replace(Params(twist_mode=twist), obstacle_range=r,
                                contact_ends_episode=ends)
        env = TidyCarryEnv("T1", p)
        rng = np.random.default_rng(CONFIGS.index(cfg))
        t, seed = 0, 0
        while t < 600:
            env.reset(scene=dataclasses.replace(scene_from_seed(task, 1000 + seed, p, layout),
                                                time_limit_s=6.0))
            seed += 1
            while t < 600:
                _, _, te, tr, info = env.step(_actions(rng, t, "f64", calm=seed % 4 == 0))
                seen.update(e.split(":")[0] for e in info["events"])
                t += 1
                if te or tr:
                    break
    assert {"detach", "touch", "collision", "timeout"} <= seen, seen


# -------------------------------------------------------------------------------------------------
# the public observation functions
# -------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("r", [4.0, None, (4.0, 1.5), (0, 4.0), 0, 0.0, (math.inf, 0.0), 1.0])
@pytest.mark.parametrize("task", ["T1", "T8", "Maze"])
def test_public_observation_functions(task, r):
    """observe_views / observe / observe_all / robot_view on views of real states: the old bits,
    with seats given or not (a scalar range needs none), single views, and the ValueError of a
    pair range without seats."""
    p = dataclasses.replace(Params(), obstacle_range=r)
    env = TidyCarryEnv(task, p)
    env.reset(scene=scene_from_seed(task, 3, p))
    rng = np.random.default_rng(5)
    for t in range(150):
        env.step(_actions(rng, t, "f64"))
        if env.outcome is not None:
            env.reset(scene=scene_from_seed(task, 4 + t, p))
        raw = env.raw_state()
        assert _same(observe_all(raw, env.obs_space, p), _old_observe_all(raw, env.obs_space, p))
        for i in range(2):
            v_new, v_old = robot_view(raw, i), _old_robot_view(raw, i)
            assert _same(dataclasses.astuple(v_new), dataclasses.astuple(v_old))
            assert _same(observe(v_new, env.obs_space, p, seat=i),
                         _old_observe_views([v_old], env.obs_space, p, (i,))[0])
        views = [robot_view(raw, 1), robot_view(raw, 0), robot_view(raw, 1)]
        seats = [1, 0, 1]
        assert _same(observe_views(views, env.obs_space, p, seats),
                     _old_observe_views(views, env.obs_space, p, seats))
        assert _same(observe_views(views, env.obs_space, p, tuple(seats)),
                     _old_observe_views(views, env.obs_space, p, tuple(seats)))
        if isinstance(r, tuple):
            with pytest.raises(ValueError):
                observe_views(views, env.obs_space, p)
            with pytest.raises(ValueError):
                _old_observe_views(views, env.obs_space, p)
        else:
            assert _same(observe_views(views, env.obs_space, p),
                         _old_observe_views(views, env.obs_space, p))
        own = raw["robot_pose"][:, 0] + 1j * raw["robot_pose"][:, 1]
        assert _same(env.obs_space.distances(own), _old_distances(env.obs_space, own))
        assert _same(obs_mod._scale(p), _old_scale(p))


# -------------------------------------------------------------------------------------------------
# Lane: _obs and _guess_targets, every flag the lanes have
# -------------------------------------------------------------------------------------------------


def _parse(argv):
    import argparse

    cap = {}
    orig = argparse.ArgumentParser.parse_args

    def grab(self, *x, **k):
        cap["a"] = orig(self, ["--output-dir", "/unused", *argv])
        raise SystemExit

    argparse.ArgumentParser.parse_args = grab
    try:
        tp.main()
    except SystemExit:
        pass
    finally:
        argparse.ArgumentParser.parse_args = orig
    return cap["a"]


@contextlib.contextmanager
def _old_lane_code():
    keep = lanes._obs
    lanes._obs = _old_obs
    try:
        yield
    finally:
        lanes._obs = keep


def _old_lane(a, lane, partners):
    keep = lanes.TidyCarryEnv
    lanes.TidyCarryEnv = _OldEnv
    try:
        with _old_lane_code():
            ln = lanes.Lane(a, lane, partners)
    finally:
        lanes.TidyCarryEnv = keep
    assert type(ln.env) is _OldEnv
    ln._guess_targets = _old_guess_targets.__get__(ln)
    return ln


BASE = ["--contact-ends", "--r-idle", "0.003", "--r-spin", "0.05", "--r-bump", "0.05",
        "--lanes", "8", "--seed", "3"]
LANE_ARGS = [
    (["--scenes", "T1:1,T4:1,T8:1", "--native-step", "auto", "--self-mirror", "0.5"], "self"),
    (["--scenes", "T1:1,T8e:1", "--sight-pairs", "0:4@1,4:1.5@1,6:0@1", "--reader", "3",
      "--self-mirror", "1.0"], "self"),
    (["--scenes", "T4e:1,T8:1", "--sight-ranges", "4,1.5,9", "--obstacle-range", "none",
      "--twist-mode", "rigid", "--noise-ramp", "300"], "self"),
    (["--scenes", "T1:1,T8:1", "--obstacle-range", "0", "--wrist-noise", "0,0",
      "--scripted", "easy:1,firm:1,wrong:1", "--scripted-lanes", "8"], "scripted"),
    (["--scenes", "T1:1,T4:1", "--sight-pairs", "0:4@1", "--scripted", "easy:1,changer:1",
      "--scripted-lanes", "8", "--native-step", "auto"], "scripted"),
]


@pytest.mark.parametrize("argv,kind", LANE_ARGS)
def test_lane_step_is_the_old_lane(monkeypatch, argv, kind):
    real = tp.train_params

    def short(a):
        return dataclasses.replace(real(a), time_limit=3.0)

    monkeypatch.setattr(lanes, "train_params", short)
    a = _parse(argv + BASE)
    lane = 2
    assert tp.lane_kind(a, lane) == kind
    partners = tp.lane_partners(a, lane, None)
    old_partners = tp.lane_partners(a, lane, None)
    new = lanes.Lane(a, lane, partners)
    old = _old_lane(a, lane, old_partners)
    with _old_lane_code():
        o_old = old.reset()
    assert _same(o_old, new.reset())
    rng = np.random.default_rng(11)
    seats = 1 if partners else 2
    trips = 0
    for t in range(700):
        x = _actions(rng, t, "f32")[:seats]
        with _old_lane_code():
            got_old = old.step(x.copy())
        got_new = new.step(x.copy())
        assert _same(got_old, got_new), f"step {t}"
        trips += got_new[4] is not None
    assert trips >= 5


@pytest.mark.parametrize("native_on", [False, True])
def test_a_copied_env_steps_on_its_own_data(native_on, tmp_path, monkeypatch):
    """copy.deepcopy / pickle of an env mid-trip: the copy's cached views are of its own MjData
    (not copies of the original's arrays), and with the C loop on it gets its own handle. Both
    then give the same trip, and stepping one leaves the other alone."""
    import pickle

    from who_leads.envs.tidycarry import native

    monkeypatch.setenv("WHO_LEADS_NATIVE_DIR", str(tmp_path / "native"))
    env = TidyCarryEnv("T4", Params())
    if native_on:
        try:
            env.use_native()
        except native.NativeUnavailable as why:
            pytest.skip(str(why))
    env.reset(seed=3)
    rng = np.random.default_rng(0)
    acts = rng.uniform(-0.6, 0.6, (40, 2, 3))
    for a in acts[:5]:
        env.step(a)
    twin, third = copy.deepcopy(env), pickle.loads(pickle.dumps(env))
    for e in (twin, third):
        assert np.shares_memory(e._qpos, e.data.qpos)
        assert not np.shares_memory(e._qpos, env.data.qpos)
        assert (e._native is not None) == native_on and e._stepper is None
    before = env.data.qpos.copy()
    out_twin = [twin.step(a) for a in acts[5:25]]
    assert env.data.qpos.tobytes() == before.tobytes()  # the original did not move
    out_third = [third.step(a) for a in acts[5:25]]
    out_env = [env.step(a) for a in acts[5:25]]
    for x, y, z in zip(out_env, out_twin, out_third, strict=True):
        assert x[0].tobytes() == y[0].tobytes() == z[0].tobytes()
        assert x[2:4] == y[2:4] == z[2:4]
    assert env.data.qpos.tobytes() == twin.data.qpos.tobytes() == third.data.qpos.tobytes()
