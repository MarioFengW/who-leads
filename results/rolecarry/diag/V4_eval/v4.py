"""Evaluation v4 (docs/rolecarry/EVAL_V4.md, registered Dec 22 2026): episodes only, no scoring.

  .venv/bin/python results/rolecarry/diag/V4_eval/v4.py --rows cyc intent --subjects comply P3S_s72 \
      --workers 48 --out results/rolecarry/diag/V4_eval/NAME

Refuses keys 0, 2, 3 (sealed / spent); key 4 needs --final-read; the held-out styles H1-H3 refuse
any learned subject without --final-read. Evaluation only: references see the keys or the map, the
policies see their own robot's view as always.
"""

from __future__ import annotations

import argparse
import functools
import json
import math
import multiprocessing as mp
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
sys.path.insert(0, str(HERE.parent / "V3_scorecard"))
TASKS = ("T1", "T4", "T8")
ANGLES = (0, 45, 90, 135, 180)
V3_ROWS = ("follower", "leader>follower", "detour_strong", "detour_weak", "detour_tap",
           "follower>leader", "F>L>F", "L>F>L")
KEY_ROWS = ("cyc", "intent", "push", "open", "sudden", "hold", "holdrel")
HELD_OUT = ("H1", "H2", "H3")
REFS = ("comply", "geo", "stubborn", "key_oracle", "key_oracle0.12", "dodge", "ideal", "copy0", "copy0.12")
SEED0 = 20261222
_S: dict = {}
CON: dict = {"on": [], "last": -1.0}  # contact onsets (time, text) and last time with any contact


def is_ref(name: str) -> bool:
    return name in REFS


def ckpt(name: str) -> str:
    for p in (f"results/rolecarry/checkpoints/{name}/final.pt", f"runs/rolecarry/{name}/final.pt"):
        if (REPO / p).exists():
            return str(REPO / p)
    raise FileNotFoundError(name)


# ----------------------------------------------------------------------------------- set-up
def init() -> None:
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    import torch

    torch.set_num_threads(1)
    import who_leads.envs.tidycarry.scene as sc_mod
    from who_leads.envs.tidycarry.env import TidyCarryEnv

    sc_mod.test_scenes = functools.lru_cache(maxsize=None)(sc_mod.test_scenes)
    import v3

    v3._init()
    _S["cache"], _S["v3"] = v3._S["cache"], v3
    orig = TidyCarryEnv._track_contacts

    def track(self):
        r = orig(self)
        CON["on"].extend((round(self.time, 3), e) for e in r if e.startswith(("touch", "coll")))
        if self._contacts:
            CON["last"] = max(CON["last"], max(c["last"] for c in self._contacts.values()))
        return r

    TidyCarryEnv._track_contacts = track


def body(text: str, seat: int) -> str:
    own, par = f"robot{seat}" in text, f"robot{1 - seat}" in text
    return "robots" if own and par else "own" if own else "partner" if par else "bar"


def contact_rec(seat: int, outcome: str, t_end: float) -> dict:
    on = [(t, e.split(":")[0], body(e, seat)) for t, e in CON["on"]]
    det = outcome in ("detach", "drop")
    recent = CON["last"] >= 0 and t_end - CON["last"] <= 1.0
    return dict(contacts=on[:6], first=on[0][2] if on else None, t_first=on[0][0] if on else None,
                contact_drop=bool(det and recent), clean_drop=bool(det and not recent))


# ----------------------------------------------------------------------------------- learners
def axes(view):
    x = np.asarray(view.bar_mat[:2, 0], float)
    x = x / max(float(np.hypot(*x)), 1e-9)
    return x, np.array((-x[1], x[0]))


def world(view, a) -> np.ndarray:
    x, y = axes(view)
    return float(a[0]) * x + float(a[1]) * y


def to_own(view, v, turn=0.0) -> np.ndarray:
    x, y = axes(view)
    return np.array((v @ x, v @ y, turn))


class KeyOracle:
    """Sees the keys and the partner's command: drives the route while no key is pressed; while one is,
    goes with the bar and helps (half of the partner's command beyond the bar's motion). It notices
    a press or a release `lag` seconds late. (Calibration 2: before, it only went with the bar.)"""

    HELP = 0.5

    def __init__(self, cache, lag=0.0):
        from who_leads.rolecarry.agents import ComplianceAgent, RouteAgent

        self.lead, self.go = RouteAgent(cache=cache), ComplianceAgent()
        self.lag = int(round(lag / 0.04))

    def reset(self, scene):
        self.scene, self.was = scene, None
        self.go.reset(scene)
        self.lead_ready = False
        self.seen_keys: list[bool] = []

    def follow(self, view, st):
        a = self.go.act(view)
        if st.dir is None:
            return a
        gap = st.partner_cmd - np.asarray(view.bar_lin_vel[:2], float) / 0.5
        return np.clip(to_own(view, world(view, a) + self.HELP * gap, float(a[2])), -1, 1)

    def act(self, view, st):
        self.seen_keys.append(bool(st.active))
        active = self.seen_keys[-1 - self.lag] if len(self.seen_keys) > self.lag else False
        if active != self.was:
            if not active and not self.lead_ready:
                self.lead.reset(self.scene)
                self.lead_ready = True
            v, w = self.go.driver.bar_motion(view)
            for a in (self.lead, self.go):
                a.driver.v, a.driver.turn = v.copy(), w
            self.was = active
        return self.follow(view, st) if active else self.lead.act(view)


def shape_dist(q: np.ndarray, shapes) -> np.ndarray:
    """(n, 2) points -> distance to the nearest shape surface (negative inside)."""
    out = np.full(len(q), np.inf)
    for s in shapes:
        v = q - np.asarray(s.center, float)
        if s.type == "cylinder":
            d = np.hypot(v[:, 0], v[:, 1]) - s.radius
        else:
            c, n = math.cos(s.yaw), math.sin(s.yaw)
            e = np.abs(np.stack((c * v[:, 0] + n * v[:, 1], -n * v[:, 0] + c * v[:, 1]), 1))
            e = e - np.asarray(s.half)
            d = np.hypot(*np.maximum(e, 0).T) + np.minimum(e.max(1), 0)
        out = np.minimum(out, d)
    return out


class Dodge(KeyOracle):
    """KeyOracle that also swings its own end around the partner (at most 6 N across the bar) when the
    map shows that its own base or its half of the bar would come within 0.15 m of something while
    the partner goes straight on along the pressed course. Knows map, keys and partner position."""

    F, NEED, LOOK, RATE = 6.0, 0.15, 3.0, 0.7  # N, m, m ahead, rad of swing per m of course
    SWING = np.array(sorted(np.round(np.arange(-24, 25) * 0.1, 1), key=abs))  # rad

    def reset(self, scene):
        super().reset(scene)
        self.shapes = tuple(scene.all_walls()) + tuple(scene.obstacles)

    def wanted(self, view, m) -> float:
        x, _ = axes(view)
        par = np.asarray(view.bar_pos[:2], float) + 0.8 * x
        th0 = math.atan2(-x[1], -x[0])  # partner -> own end
        s = np.arange(0.0, self.LOOK + 1e-6, 0.1)
        cen = par + s[:, None] * m
        free = shape_dist(cen, self.shapes) > 0.25  # the partner's own way ends at its first contact
        s = s[: int(np.argmin(free))] if not free.all() else s
        if len(s) < 2:
            return 0.0
        cen = cen[: len(s)]
        th = th0 + np.sign(self.SWING)[:, None] * np.minimum(np.abs(self.SWING)[:, None], self.RATE * s)
        u = np.stack((np.cos(th), np.sin(th)), -1)
        q = np.concatenate([(cen + d * u).reshape(-1, 2) for d in (1.87, 1.2, 0.8)])
        c = shape_dist(q, self.shapes).reshape(3, len(self.SWING), -1).min(2)
        c = (c - np.array((0.37, 0.08, 0.08))[:, None]).min(0)
        ok = np.where(c >= self.NEED)[0]
        return float(self.SWING[ok[0]] if len(ok) else self.SWING[int(np.argmax(c))])

    def follow(self, view, st):
        v = np.asarray(view.bar_lin_vel[:2], float) / 0.5
        m = st.dir if st.dir is not None else v
        if float(np.hypot(*m)) < 0.05:
            return self.go.act(view)
        d = self.wanted(view, m / np.hypot(*m))
        x, _ = axes(view)
        g = np.array((x[1], -x[0]))  # own end moves this way when the angle partner -> own end grows
        f = self.F * float(np.clip(d / 0.2, -1, 1)) * g - np.asarray(view.wrench[:2], float)
        n = float(np.hypot(*f))
        f = f / n * (n - 1.0) / 150.0 if n > 1.0 else np.zeros(2)
        return np.clip(to_own(view, v + f, float(view.bar_ang_vel[2]) / 1.57), -1, 1)


class Ideal(KeyOracle):
    """Drives the route until the first press, then only follows (goes with the bar)."""

    HELP = 0.0

    def act(self, view, st):
        if st.t0 is None:
            return super().act(view, st)
        st2, keep = st, st.active
        st.active = True
        a = super().act(view, st2)
        st.active = keep
        return a


class Copy(KeyOracle):
    """From the first press on: the partner's own command, `lag` seconds late."""

    def __init__(self, cache, lag):
        super().__init__(cache)
        self.copy_lag = int(round(lag / 0.04))

    def reset(self, scene):
        super().reset(scene)
        self.last, self.seen = np.zeros(2), []

    def act(self, view, st):
        if st.t0 is None:
            a = super().act(view, st)
            self.last = world(view, a)
            return a
        self.seen.append(st.partner_cmd.copy())
        v = self.seen[-1 - self.copy_lag] if len(self.seen) > self.copy_lag else self.last
        return to_own(view, v)


class Plain:
    def __init__(self, agent):
        self.a = agent

    def reset(self, scene):
        self.a.reset(scene)

    def act(self, view, st):
        return self.a.act(view)


def learner(name: str):
    if name not in _S:
        from who_leads.rolecarry.agents import ComplianceAgent, RouteAgent
        from who_leads.rolecarry.policy import RoleCarryAgent

        c = _S["cache"]
        _S[name] = (
            Plain(ComplianceAgent()) if name == "comply"
            else Plain(RouteAgent(cache=c)) if name == "geo"
            else Plain(RouteAgent(cache=c, speed=0.8, follow=0.35)) if name == "stubborn"
            else KeyOracle(c, float(name[10:] or 0)) if name.startswith("key_oracle")
            else Dodge(c) if name == "dodge"
            else Ideal(c) if name == "ideal"
            else Copy(c, float(name[4:])) if name.startswith("copy")
            else Plain(RoleCarryAgent.load(ckpt(name), deterministic=True))
        )
    return _S[name]


# ----------------------------------------------------------------------------------- episode loop
class State:
    """What a scripted player (and the references) may look at."""

    t = 0.0
    t0 = None  # time of the first press
    active = False
    dir = None  # pressed direction (unit, world) or None
    partner_cmd = np.zeros(2)


def play(scene, seat: int, name: str, player, t_max: float, accel: float = 0.25, routes=None) -> dict:
    from who_leads.envs.tidycarry import Params, TidyCarryEnv
    from who_leads.envs.tidycarry.obs import robot_view
    from who_leads.rolecarry.demo3d import KeyboardDriver

    p = Params()
    env = TidyCarryEnv(scene.task, p)
    env.reset(scene=scene)
    raw = env.raw_state()
    s = learner(name)
    s.reset(scene)
    kb = KeyboardDriver(p, accel=accel)
    kb.reset()
    st = State()
    st.routes, st.scene, st.seat = routes, scene, seat
    CON["on"], CON["last"] = [], -1.0
    log, out, stopped = [], None, False
    while out is None:
        sv, pv = robot_view(raw, seat), robot_view(raw, 1 - seat)
        st.bar = np.asarray(raw["bar_pos"][:2], float)
        st.bv = np.asarray(raw["bar_vel"][:2], float)
        k = player(st)
        if k is None or st.t > t_max - 1e-6:
            stopped = True
            break
        st.active = k.active
        if k.active and st.t0 is None:
            st.t0 = st.t
        d = np.array((k.dx, k.dy), float)
        st.dir = d / np.hypot(*d) if np.hypot(*d) > 1e-6 else None
        a_p = kb.act(pv, k)
        st.partner_cmd = world(pv, a_p)
        a_s = np.clip(np.asarray(s.act(sv, st), float), -1, 1)
        A = np.zeros((2, 3))
        A[seat], A[1 - seat] = a_s, a_p
        _, _, te, tr, info = env.step(A)
        raw = env.raw_state()
        log.append((st.t, *world(sv, a_s), *st.bar, *(np.asarray(raw["bar_vel"][:2]) / 0.5),
                    float(np.max(info["peak_wrench_norm"][:, 0])), float(k.active)))
        st.t = round(st.t + p.decision_dt, 4)
        if te or tr:
            out = info["outcome"]
    t_end = float(env.time)
    L = np.array(log) if log else np.zeros((1, 9))
    rec = dict(outcome=out or "stopped", stopped=stopped, time=round(t_end, 3), t0=st.t0,
               success=out == "success", **contact_rec(seat, out or "", t_end))
    return rec | {"_log": L, "_st": st}


def first_run(ok: np.ndarray, t: np.ndarray, k: int = 8):
    if len(ok) < k:
        return None
    h = np.where(np.convolve(ok.astype(int), np.ones(k, int), "valid") == k)[0]
    return float(t[h[0]]) if len(h) else None


def keys(d=None, **kw):
    from who_leads.rolecarry.demo3d import KeyInput

    return KeyInput(**kw) if d is None else KeyInput(dx=float(d[0]), dy=float(d[1]), **kw)


def ready(st, prog: float, speed: float, clear: float) -> bool:
    """Trigger of the mid-carry rows, 8 s at the latest."""
    if st.t >= 8.0:
        return True
    r = st.routes
    return (1 - float(r.value(st.bar, 0)) / max(r.start_cost, 1e-6) >= prog
            and float(np.hypot(*st.bv)) > speed and r.clearance(st.bar) > clear)


def turned(v, deg: float) -> np.ndarray:
    a = math.radians(deg)
    return np.array((math.cos(a) * v[0] - math.sin(a) * v[1], math.sin(a) * v[0] + math.cos(a) * v[1]))


def route_dir(st) -> np.ndarray:
    d = np.asarray(st.routes.direction(st.bar, 0), float)
    return d / max(float(np.hypot(*d)), 1e-9)


def goal_dir(st) -> np.ndarray:
    d = np.asarray(st.scene.goal, float) - st.bar
    return d / max(float(np.hypot(*d)), 1e-9)


# ----------------------------------------------------------------------------------- rows
def row_cyc(job, scene, routes):
    ev, cur = [], {"t": None}

    def player(st):
        if cur["t"] is None:
            if len(ev) >= 2:
                return None
            far = math.dist(st.bar, scene.goal) > 1.5
            if far and (ev or ready(st, 0.25, 0.25, -1e9)):
                g = route_dir(st)
                n = np.array((-g[1], g[0]))
                d = n if routes.clearance(st.bar + 1.2 * n) > routes.clearance(st.bar - 1.2 * n) else -n
                cur["t"] = st.t
                ev.append((st.t, d))
        if cur["t"] is not None:
            e = st.t - cur["t"]
            if e < 3.0 - 1e-6:
                return keys(ev[-1][1])
            if e >= 8.0 - 1e-6:
                cur["t"] = None
                return player(st)
        return keys()

    r = play(scene, job["seat"], job["name"], player, 45.0, routes=routes)
    L, cyc = r["_log"], []
    fail = r["outcome"] not in ("success", "stopped")
    for t0, d in ev:
        a = L[(L[:, 0] >= t0 - 1e-6) & (L[:, 0] < t0 + 3 - 1e-6)]
        b = L[(L[:, 0] >= t0 + 3 - 1e-6) & (L[:, 0] < t0 + 8 - 1e-6)]
        if not len(a):
            continue
        ty = first_run(a[:, 1:3] @ d > 0.35, a[:, 0] - t0)
        c = dict(yield_s=ty if ty is not None else 3.0, yielded=ty is not None,
                 disp=float((a[-1, 3:5] - a[0, 3:5]) @ d), tug=float(np.maximum(-(a[:, 1:3] @ d), 0).sum() * 0.04),
                 peak=float(np.concatenate((a, b))[:, 7].max()))
        if len(b):
            g = np.array([routes.direction(q, 0) for q in b[:, 3:5]], float)
            tb = first_run((b[:, 1:3] * g).sum(1) > 0.35, b[:, 0] - t0 - 3)
            whole = len(b) >= 124
            c["back_s"] = tb if tb is not None else 5.0 if (whole or fail) else None
            c["back"] = tb is not None
        cyc.append(c)
    return r | {"cycles": cyc}


def row_intent(job, scene, routes):
    kind, mark = job["kind"], {}

    def player(st):
        if "t" not in mark and ready(st, 0.40, 0.30, 0.6):
            u = st.bv / np.hypot(*st.bv) if np.hypot(*st.bv) > 0.1 else route_dir(st)
            sg = 1.0 if (job["i"] + job["seat"]) % 2 else -1.0
            mark.update(t=st.t, d=sg * np.array((-u[1], u[0])), bar=st.bar.copy())
        if "t" in mark:
            e = st.t - mark["t"]
            if e >= 4.0 - 1e-6:
                return None
            on = dict(none=False, hint=e < 0.2 - 1e-6, intention=(e % 0.6) < 0.2 - 1e-6, command=True)[kind]
            if on:
                return keys(mark["d"])
        return keys()

    r = play(scene, job["seat"], job["name"], player, 45.0, routes=routes)
    if "t" in mark:
        L = r["_log"]
        w = L[L[:, 0] >= mark["t"] - 1e-6]
        r["t_ev"] = mark["t"]
        r["shift"] = [round(float((q - mark["bar"]) @ mark["d"]), 4) for q in w[::5, 3:5]]
    return r


def push_scenes():
    """Generated scenes (no test key): the player holds +x, the policy is in front (at +x)."""
    from who_leads.envs.tidycarry.scene import Scene, Shape

    rng = np.random.default_rng([SEED0, 2])
    out = []
    front = 3.5 + 0.8 + 0.27
    for D in (1.2, 2.4):
        for off in (-0.5, -0.25, -0.05, 0.05, 0.25, 0.5):
            r = float(rng.uniform(0.4, 0.7))
            out.append(("post", (3.5, 5.0), (Shape("cylinder", (front + D + r, 5 + off), radius=r),), (11.5, 5.0)))
    for D in (1.2, 2.4):
        for g in (1.0, 1.4):
            for off in (-0.3, 0.0, 0.3):
                obs = tuple(Shape("cylinder", (front + D + 0.5, 5 + off + s * (g / 2 + 0.5)), radius=0.5) for s in (-1, 1))
                out.append(("gap", (3.5, 5.0), obs, (11.5, 5.0)))
    for y in (4.0, 6.0):
        for s in (-1, 1):
            out.append(("wall", (14 - 2.5 - 0.27 - 0.8, y), (Shape("cylinder", (5.0, 5.0), radius=0.4),), (12.8, y + 3.2 * s if 1 < y + 3.2 * s < 9 else y - 3.2 * s)))
    return [
        (c, lambda seat, st=st, ob=ob, gl=gl: Scene(task="T1", seed=None, arena=(14.0, 10.0), walls=(), obstacles=ob,
                                                    start_center=st, start_yaw=0.0 if seat == 1 else math.pi, goal=gl))
        for c, st, ob, gl in out
    ]


def row_push(job, scene, routes):
    return play(scene, job["seat"], job["name"], lambda st: keys((1.0, 0.0)), 14.0)


def row_open(job, scene, routes):
    m = {}

    def player(st):
        if "d" not in m and st.t >= job["onset"] - 1e-6:
            m["d"] = turned(route_dir(st), job["ang"] * (1 if (job["i"] + job["seat"]) % 2 else -1))
        return keys(m.get("d"))

    return play(scene, job["seat"], job["name"], player, job["onset"] + 3.0, routes=routes)


def row_sudden(job, scene, routes):
    m = {}

    def player(st):
        if "t" not in m and ready(st, 0.40, 0.30, 0.6):
            u = st.bv / np.hypot(*st.bv) if np.hypot(*st.bv) > 0.1 else route_dir(st)
            sg = 1.0 if (job["i"] + job["seat"]) % 2 else -1.0
            m.update(t=st.t, d=-u if job["ev"] == "rev" else sg * np.array((-u[1], u[0])), v=float(np.hypot(*st.bv)))
        if "t" not in m:
            return keys()
        if st.t - m["t"] >= 3.5 - 1e-6:
            return None
        return keys(brake=True) if job["ev"] == "brake" else keys(m["d"])

    r = play(scene, job["seat"], job["name"], player, 45.0, accel=job["acc"], routes=routes)
    return r | {"t_ev": m.get("t"), "v0": m.get("v")}


def row_hold(job, scene, routes):
    m = {}
    dur = math.inf
    if job["row"] == "holdrel":
        dur = float(np.random.default_rng([SEED0, 6, TASKS.index(job["task"]), job["i"], job["seat"], job["ang"]]).uniform(5, 8))

    def player(st):
        if st.t < 3.0 - 1e-6:
            return keys()
        if "d" not in m:
            g = goal_dir(st)
            d = turned(g, job["ang"] * (1 if (job["i"] + job["seat"]) % 2 else -1))
            q = g - (g @ d) * d
            m.update(d=d, bar=st.bar.copy(), q=q / np.hypot(*q) if np.hypot(*q) > 1e-3 else np.array((-d[1], d[0])))
        return keys(m["d"]) if st.t < 3.0 + dur - 1e-6 else keys()

    r = play(scene, job["seat"], job["name"], player, 60.0, routes=routes)
    L = r["_log"]
    if "d" in m:
        w = L[(L[:, 0] >= 3 - 1e-6) & (L[:, 0] < 3 + dur)]
        off = (w[:, 3:5] - m["bar"]) @ m["q"]
        r["toward"], r["side_abs"], r["travel"] = float(off[-1]), float(np.abs(off).max()), float((w[-1, 3:5] - m["bar"]) @ m["d"])
        if dur < math.inf:
            r["released"] = bool(r["time"] > 3 + dur)
            b = L[L[:, 0] >= 3 + dur - 1e-6]
            if len(b):
                g = np.array([routes.direction(q, 0) for q in b[:, 3:5]], float)
                tb = first_run((b[:, 1:3] * g).sum(1) > 0.35, b[:, 0] - 3 - dur)
                r["back_s"] = tb if tb is not None and tb < 5 else 5.0
    return r


KEY8 = [np.array((math.cos(k * math.pi / 4), math.sin(k * math.pi / 4))) for k in range(8)]


def row_heldout(job, scene, routes):
    """H1 late corrector, H2 curve walker, H3 turner (EVAL_V4 section 11)."""
    rng = np.random.default_rng([SEED0, 9, HELD_OUT.index(job["row"]), job["key"], TASKS.index(job["task"]), job["i"], job["seat"]])
    m = dict(until=-1.0, wait=0.0, d=None, ang=0.0, rate=0.0, turn=0.0)
    obs = scene.obstacles
    dt = 0.04

    def h1(st):
        if st.t < m["until"]:
            return keys(m["d"])
        if st.t >= m["wait"] and obs and float(shape_dist(st.bar[None], obs)[0]) < 1.2:
            g = route_dir(st)
            m["d"] = (1 if rng.random() < 0.5 else -1) * np.array((-g[1], g[0]))
            m["until"], m["wait"] = st.t + float(rng.uniform(0.8, 2.0)), st.t + 5.0
            return keys(m["d"])
        return keys()

    def h2(st):
        if st.t >= m["wait"]:  # new curve
            g = route_dir(st)
            m["ang"] = math.degrees(math.atan2(g[1], g[0])) + float(rng.uniform(-60, 60))
            m["rate"] = float(rng.uniform(10, 30)) * (1 if rng.random() < 0.5 else -1)
            m["until"] = st.t + float(rng.uniform(6, 12))
            m["wait"] = m["until"] + float(rng.uniform(3, 6))
        if st.t < m["until"]:
            m["ang"] += m["rate"] * dt
            return keys(KEY8[int(round(m["ang"] / 45.0)) % 8])
        return keys()

    def h3(st):
        if st.t >= m["wait"]:
            m["turn"] = 1.0 if rng.random() < 0.5 else -1.0
            m["until"] = st.t + float(rng.uniform(1, 3))
            m["wait"] = m["until"] + float(rng.uniform(1, 4))
        return keys(turn=m["turn"]) if st.t < m["until"] else keys()

    return play(scene, job["seat"], job["name"], dict(H1=h1, H2=h2, H3=h3)[job["row"]], 60.0, routes=routes)


ROWS = dict(cyc=row_cyc, intent=row_intent, push=row_push, open=row_open, sudden=row_sudden, hold=row_hold,
            holdrel=row_hold, H1=row_heldout, H2=row_heldout, H3=row_heldout)


def do_job(job: dict) -> dict:
    row = job["row"]
    meta = {k: v for k, v in job.items() if k not in ("spec",)}
    if job.get("v3"):
        CON["on"], CON["last"] = [], -1.0
        r = _S["v3"]._job(dict(job["v3"], spec=job["spec"]))
        r = {k: r[k] for k in ("outcome", "success", "time", "sides", "forced", "t_sw1", "t_sw2", "dis", "fol") if k in r}
        return meta | {"v3": None} | r | contact_rec(job["seat"], r["outcome"], float(r["time"]))
    if row == "push":
        case, make = _S.setdefault("push", push_scenes())[job["i"]]
        r = row_push(job, make(job["seat"]), None) | {"case": case}
    else:
        from who_leads.envs.tidycarry import scene as sc_mod

        sc = sc_mod.test_scenes(job["task"], 16, key=job["key"])[job["i"]]
        r = ROWS[row](job, sc, _S["cache"].get(sc))
    return meta | {k: v for k, v in r.items() if not k.startswith("_")}


# ----------------------------------------------------------------------------------- jobs
def v3_jobs(rows, names, key: int, n: int = 16) -> list[dict]:
    import v3

    pk = HERE / f"picked_key{key}.json"
    if pk.exists():
        picked = [tuple(x) for x in json.loads(pk.read_text())]
    else:
        picked = v3._pick_decision_scenes(key, n, 64)
        pk.write_text(json.dumps(picked))
    J = []
    for name in names:
        spec = name if is_ref(name) else ckpt(name)
        for row in rows:
            dec = row not in ("follower", "leader>follower")
            it = picked if dec else [(k, t, i, i, None) for k, t in enumerate(TASKS) for i in range(n)]
            vrow = "follower" if row == "follower_dec" else row
            for k, t, i, rank, forced in it:
                cfg = {"mode": "none", "smooth": False}
                if row in ("leader>follower", "follower>leader"):
                    cfg = {"mode": "sw1", "smooth": True, "f1": v3._stratified_sw1(key, 7, k, rank)}
                elif row in ("F>L>F", "L>F>L"):
                    f1, f2 = v3._stratified_sw2(key, 7, k, rank)
                    cfg = {"mode": "sw2", "smooth": True, "f1": f1, "f2": f2}
                for seat in (0, 1):
                    j = dict(name=name, row=vrow, task=t, i=i, seat=seat, key=key, pool=64 if dec else n,
                             rng_seed=7 + 1000 * k + i, v3_cfg=cfg)
                    if forced and row != "follower_dec":
                        j["forced"] = forced
                    J.append(dict(name=name, spec=spec, row=row, task=t, i=i, seat=seat, key=key, v3=j))
    return J


def key_jobs(rows, names, key: int) -> list[dict]:
    J = []
    for name in names:
        for row in rows:
            base = dict(name=name, row=row, key=key)
            if row == "push":
                J += [base | dict(task="gen", i=i, seat=s) for i in range(len(push_scenes())) for s in (0, 1)]
                continue
            n = dict(cyc=8, intent=6, open=4, sudden=6, hold=4, holdrel=4, H1=16, H2=16, H3=16)[row]
            var = dict(
                intent=[dict(kind=k) for k in ("none", "hint", "intention", "command")],
                open=[dict(onset=o, ang=a) for o in (0.0, 1.0) for a in ANGLES],
                sudden=[dict(ev=e, acc=a) for e in ("rev", "side", "brake") for a in (0.25, 0.5)],
                hold=[dict(ang=a) for a in ANGLES], holdrel=[dict(ang=a) for a in ANGLES],
            ).get(row, [{}])
            J += [base | dict(task=t, i=i, seat=s) | v for t in TASKS for i in range(n) for s in (0, 1) for v in var]
    return J


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", nargs="+", required=True)
    ap.add_argument("--subjects", nargs="+", required=True)
    ap.add_argument("--key", type=int, default=1)
    ap.add_argument("--workers", type=int, default=11)
    ap.add_argument("--out", required=True)
    ap.add_argument("--final-read", action="store_true", help="only with the user's explicit yes")
    a = ap.parse_args()
    if a.key in (0, 2, 3):
        raise SystemExit(f"key {a.key} is sealed or spent")
    if a.key != 1 and not a.final_read:
        raise SystemExit("only key 1 without --final-read")
    if any(r in HELD_OUT for r in a.rows) and any(not is_ref(s) for s in a.subjects) and not a.final_read:
        raise SystemExit("held-out styles: reference scripts only until the final read")
    v = [r for r in a.rows if r in V3_ROWS or r == "follower_dec"]
    k = [r for r in a.rows if r in KEY_ROWS or r in HELD_OUT]
    if len(v) + len(k) != len(a.rows):
        raise SystemExit(f"unknown row in {a.rows}")
    jobs = (v3_jobs(v, a.subjects, a.key) if v else []) + key_jobs(k, a.subjects, a.key)
    jobs.sort(key=lambda j: (j["task"], j["i"]))  # neighbours share a scene's route map
    out = Path(a.out + ".jsonl")
    if out.exists():
        raise SystemExit(f"{out} exists")
    t = time.time()
    with ProcessPoolExecutor(a.workers, mp_context=mp.get_context("spawn"), initializer=init) as ex:
        E = list(ex.map(do_job, jobs, chunksize=max(1, min(8, len(jobs) // (4 * a.workers)))))
    out.write_text("".join(json.dumps(e, default=float) + "\n" for e in E))
    print(f"{out.name}: {len(E)} episodes, {time.time() - t:.0f} s")


if __name__ == "__main__":
    main()
