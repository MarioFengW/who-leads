"""Phase-2 Demo-Player Stress Test Suite (PLAN Dec 21 17:10).

Evaluates 7 out-of-distribution / human-demo player styles on key 1 (T1, T4, T8 x 16 scenes x 2
seats = 96 episodes/row), paired across subjects and next to comply / geo / role_oracle baselines:
  1. post_reverse     PASSIVE until progress >= 0.45, then 6 s smooth pull opposite to shortest
                      route (-gdir), then releases back to PASSIVE
  2. random_walk      smoothly picks a random unit direction every 2-4 s (gain 0.6, c 0.25)
  3. obstacle_seeker  smoothly steers directly toward nearest obstacle (<3 m) or wall (gain 0.7)
  4. orienting_leader detour_strong leader that turns the bar so its own end leads in open space
  5. v7_long_press    detour_strong with 8-key quantized wishes (leader_ctl='v7')
  6. tap_fast         detour tapping leader (period 0.4 s, duty 0.4, 0.5 m/s^2 tap ramp)
  7. tap_slow         detour tapping leader (period 1.5 s, duty 0.35, 0.5 m/s^2 tap ramp)

Safety: forbids scene key 0 (sealed) and key 2 (spent).
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import multiprocessing as mp
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "V3_scorecard"))
import v3  # noqa: E402

TASKS = ("T1", "T4", "T8")
ROWS = (
    "post_reverse",
    "random_walk",
    "obstacle_seeker",
    "orienting_leader",
    "v7_long_press",
    "tap_fast",
    "tap_slow",
)

_S: dict = {}
_MODE: dict = {}
_REC: dict = {}


def _oracle_mod():
    spec = importlib.util.spec_from_file_location("oracle", HERE.parent / "N_oracle/oracle.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _nearest_hazard_dir(scene, bar_xy: np.ndarray) -> np.ndarray:
    """Unit vector from bar_xy toward nearest obstacle (within 3 m), else nearest arena wall."""
    best_d = 3.0
    best_v = None
    for obs in scene.obstacles:
        c = np.asarray(obs.center, float)
        v = c - bar_xy
        d = float(np.hypot(*v))
        if d < best_d and d > 1e-6:
            best_d, best_v = d, v / d
    if best_v is not None:
        return best_v
    w, h = scene.arena
    dists = [
        (bar_xy[0], np.array([-1.0, 0.0])),
        (w - bar_xy[0], np.array([1.0, 0.0])),
        (bar_xy[1], np.array([0.0, -1.0])),
        (h - bar_xy[1], np.array([0.0, 1.0])),
    ]
    return min(dists, key=lambda x: x[0])[1]


def _init():
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    import who_leads.rolecarry.evaluation as ev
    from who_leads.rolecarry.bank import RouteCache
    from who_leads.rolecarry.partners import (
        ALIGN_MAX,
        LEAD,
        PASSIVE,
        _unit,
        _wrap,
        slow_near_obstacles,
    )

    om = _oracle_mod()
    om._patch()
    base = ev.EvalRolePartner

    class DemoPartner(base):
        def reset(self, routes, tracker, seat) -> None:
            super().reset(routes, tracker, seat)
            self.bar_frac = np.zeros(2)
            self.bar_turn = 0.0
            self.cbuf: list[float] = []
            self.dmode = ""
            # post_reverse state
            self.rev_t0: float | None = None
            self.rev_done = False
            # random_walk state
            self.rw_dir = np.array([1.0, 0.0])
            self.rw_next_t = 0.0
            # custom leading flag for custom rows
            self._custom_lead = False
            self._custom_plan = np.zeros(2)

        def setup(self, *a, **k) -> None:
            super().setup(*a, **k)
            self.dmode = _MODE["row"]
            self.t_switch = math.inf
            self.t_back = math.inf
            if self.dmode in ("tap_fast", "tap_slow"):
                self.driver.dv = 0.5 * self.params.decision_dt / self.params.max_speed
                self.comp = 0.15  # firm during tap; off-tap pressing=False goes with bar
            elif self.dmode in ("random_walk", "obstacle_seeker"):
                self.comp = 0.25

        def _smooth_reset(self) -> None:
            self.driver.v = self.bar_frac.copy()
            self.driver.turn = self.bar_turn

        def leading(self) -> bool:
            if self.dmode in ("post_reverse", "random_walk", "obstacle_seeker"):
                return self._custom_lead
            return super().leading()

        def follow_share(self) -> float:
            if self.dmode == "post_reverse":
                c = 0.15 if self._custom_lead else self.comp
                self.cbuf = [c] + self.cbuf[: self.delay]
                return self.cbuf[-1]
            if self.dmode in ("random_walk", "obstacle_seeker"):
                return 0.25
            if self.dmode in ("tap_fast", "tap_slow"):
                return 0.15 if getattr(self, "_tap_on", False) else 0.85
            return super().follow_share()

        def intent(self, view, bar_xy, bar_v):
            if self.dmode == "post_reverse":
                # Keep base tracker/state initialized on step 0
                super().intent(view, bar_xy, bar_v)
                denom = max(float(self.routes.start_cost), 1e-6)
                prog = 1.0 - float(self.routes.value(bar_xy, 0)) / denom
                if self.rev_t0 is None and not self.rev_done and prog >= 0.45:
                    self.rev_t0 = self.t
                    self._custom_lead = True
                    self.lead_t = 0.0
                    self._smooth_reset()
                    _REC["t_rev"] = self.t
                    _REC["v_rev"] = float(np.hypot(*bar_v[:2]))
                if self.rev_t0 is not None and (self.t - self.rev_t0) >= 6.0 and not self.rev_done:
                    self.rev_done = True
                    self._custom_lead = False
                    self.lead_t = 0.0
                    self._smooth_reset()
                    _REC["t_rel"] = self.t
                if self._custom_lead:
                    gdir = _unit(np.asarray(self.routes.direction(bar_xy, 0), float))
                    u = -gdir
                    self._custom_plan = u.copy()
                    return u * 0.8 * slow_near_obstacles(self.routes, bar_xy), 0.0, True
                self._custom_plan = np.zeros(2)
                return np.zeros(2), 0.0, True  # PASSIVE lazy follower

            if self.dmode == "random_walk":
                super().intent(view, bar_xy, bar_v)
                if self.t >= self.rw_next_t:
                    ang = float(self.rng.uniform(0.0, 2.0 * math.pi))
                    self.rw_dir = np.array([math.cos(ang), math.sin(ang)])
                    self.rw_next_t = self.t + float(self.rng.uniform(2.0, 4.0))
                self._custom_lead = True
                self._custom_plan = self.rw_dir.copy()
                return self.rw_dir * 0.6, 0.0, True

            if self.dmode == "obstacle_seeker":
                super().intent(view, bar_xy, bar_v)
                d = _nearest_hazard_dir(self.routes.scene, bar_xy)
                self._custom_lead = True
                self._custom_plan = d.copy()
                return d * 0.7, 0.0, True

            if self.dmode == "orienting_leader":
                u, turn, pressing = super().intent(view, bar_xy, bar_v)
                if self.mode == LEAD and slow_near_obstacles(self.routes, bar_xy) >= 0.99:
                    d = _unit(np.asarray(u, float))
                    if float(np.hypot(*d)) > 0.5:
                        # Put partner's OWN end in front: axis (own->learner) should align with -d
                        axis = view.bar_mat[:2, 0]
                        err = _wrap(math.atan2(-d[1], -d[0]) - math.atan2(axis[1], axis[0]))
                        turn = float(np.clip(0.5 * err, -ALIGN_MAX, ALIGN_MAX))
                return u, turn, pressing

            if self.dmode in ("tap_fast", "tap_slow"):
                u, turn, pressing = super().intent(view, bar_xy, bar_v)
                self._tap_on = pressing
                return u, turn, pressing

            return super().intent(view, bar_xy, bar_v)

        def act(self, view):
            v = np.asarray(view.bar_lin_vel[:2], float)
            self.bar_frac = v / self.params.max_speed
            self.bar_turn = float(view.bar_ang_vel[2]) / self.params.yaw_rate_cap
            a = super().act(view)
            if self.dmode in ("post_reverse", "random_walk", "obstacle_seeker"):
                if self._custom_lead:
                    self.plan_dir = self._custom_plan.copy()
                else:
                    self.plan_dir = np.zeros(2)
            return a

    ev.EvalRolePartner = DemoPartner

    orig_update = ev._Metrics.update

    def update(self, sv, pv, a_s, a_p, prev_bar, raw, info, scripted, r_hat):
        orig_update(self, sv, pv, a_s, a_p, prev_bar, raw, info, scripted, r_hat)
        if not hasattr(self, "dm"):
            self.dm = dict(
                rev_tug01=0.0,
                rev_n01=0,
                rev_res16=0.0,
                rev_auth16=0.0,
                rev_n16=0,
                par_ahead=0,
                mov_n=0,
            )
        if scripted is None:
            return
        bar = np.asarray(raw["bar_pos"][:2], float)
        v = bar - prev_bar
        vn = float(np.hypot(*v))
        if vn > 0.08 * info["step_dt"]:
            vd = v / vn
            r_own = np.asarray(sv.pose[:2], float)
            r_par = np.asarray(pv.pose[:2], float)
            self.dm["par_ahead"] += int(float((r_par - r_own) @ vd) > 0)
            self.dm["mov_n"] += 1
        if getattr(scripted, "dmode", "") == "post_reverse" and scripted.leading():
            ws = ev.world_cmd(sv, a_s)
            plan = scripted.plan_dir
            if float(np.hypot(*plan)) > 0.5:
                res = max(0.0, -float(ws @ plan))
                lt = scripted.lead_t
                if lt <= 1.0:
                    self.dm["rev_tug01"] += res
                    self.dm["rev_n01"] += 1
                elif lt <= 6.0:
                    self.dm["rev_res16"] += res
                    if vn > 0.02 * info["step_dt"]:
                        self.dm["rev_auth16"] += float((v / vn) @ plan > 0.0)
                    self.dm["rev_n16"] += 1
        _REC["dm"] = self.dm

    ev._Metrics.update = update
    _S["cache"], _S["om"] = RouteCache(), om


def _subject(name: str, spec: str):
    if name in _S:
        return _S[name]
    from who_leads.rolecarry.agents import ComplianceAgent, RouteAgent

    cache, om = _S["cache"], _S["om"]
    if spec == "geo":
        a = RouteAgent(cache=cache)
    elif spec == "comply":
        a = ComplianceAgent()
    elif spec == "role_oracle":
        a = v3.RoleOracle(cache, om)
    else:
        import torch

        torch.set_num_threads(1)
        from who_leads.rolecarry.policy import RoleCarryAgent

        a = RoleCarryAgent.load(spec, deterministic=True)
    _S[name] = a
    return a


def _job(job: dict) -> dict:
    from who_leads.envs.tidycarry.scene import test_scenes
    from who_leads.rolecarry.evaluation import RoleScenario, run_episode, scenario
    from who_leads.rolecarry.partners import EFFICIENT, LEADER, PASSIVE, STEER, TESTING

    _MODE.clear()
    _MODE["row"] = job["row"]
    _REC.clear()

    scene = test_scenes(job["task"], job["pool"], key=job["key"])[job["i"]]
    routes = _S["cache"].get(scene)
    subj = _subject(job["name"], job["spec"])
    row = job["row"]
    kw: dict = dict(tier="train", rng_seed=job["rng_seed"], leader_ctl="geo")

    if row in ("post_reverse", "random_walk", "obstacle_seeker"):
        kw["role"] = RoleScenario(PASSIVE, EFFICIENT, None)
    elif row == "orienting_leader":
        kw["role"] = RoleScenario(LEADER, TESTING, "strong")
        kw["forced_sides"] = {int(k): v for k, v in job["forced"].items()}
    elif row == "v7_long_press":
        kw["role"] = RoleScenario(LEADER, TESTING, "strong")
        kw["forced_sides"] = {int(k): v for k, v in job["forced"].items()}
        kw["leader_ctl"] = "v7"
    elif row == "tap_fast":
        kw["role"] = RoleScenario(STEER, TESTING, "tap")
        kw["forced_sides"] = {int(k): v for k, v in job["forced"].items()}
        kw["partner_overrides"] = {"gain": 1.0, "tap": (0.40, (0.4, 0.4))}
    elif row == "tap_slow":
        kw["role"] = RoleScenario(STEER, TESTING, "tap")
        kw["forced_sides"] = {int(k): v for k, v in job["forced"].items()}
        kw["partner_overrides"] = {"gain": 1.0, "tap": (0.35, (1.5, 1.5))}
    else:
        raise ValueError(row)

    out = run_episode(scene, routes, job["seat"], subj, **kw)
    out = {k: v for k, v in out.items() if k != "head_err"}
    rec = dict(_REC)
    t_rev = rec.get("t_rev")
    ep_t = float(out["time"])
    is_drop = out["outcome"] in ("detach", "drop")
    rec["drop1s_rev"] = bool(t_rev is not None and is_drop and (ep_t - t_rev <= 1.0))
    meta = {k: job[k] for k in ("name", "row", "task", "i", "seat", "key", "forced") if k in job}
    return meta | out | rec


def run(a) -> None:
    if a.key in (0, 2):
        raise ValueError("Refusing sealed key 0 or spent key 2.")
    subjects = []
    if not a.no_refs:
        subjects += [("comply", "comply"), ("geo", "geo"), ("role_oracle", "role_oracle")]
    subjects += [tuple(c.split("=", 1)) for c in a.ckpt]
    picked = v3._pick_decision_scenes(a.key, a.n, a.pool)

    jobs = []
    for name, spec in subjects:
        for row in ROWS:
            if row in ("random_walk", "obstacle_seeker"):
                for k, t in enumerate(TASKS):
                    for i in range(a.n):
                        for seat in (0, 1):
                            jobs.append(
                                dict(
                                    name=name,
                                    spec=spec,
                                    row=row,
                                    task=t,
                                    i=i,
                                    seat=seat,
                                    key=a.key,
                                    pool=a.n,
                                    rng_seed=a.seed + 1000 * k + i,
                                )
                            )
            else:
                for k, t, i, _rank, forced in picked:
                    for seat in (0, 1):
                        jobs.append(
                            dict(
                                name=name,
                                spec=spec,
                                row=row,
                                task=t,
                                i=i,
                                seat=seat,
                                key=a.key,
                                pool=a.pool,
                                rng_seed=a.seed + 1000 * k + i,
                                forced=forced,
                            )
                        )

    print(f"demo-suite key={a.key} subjects={len(subjects)} rows={len(ROWS)} jobs={len(jobs)}", flush=True)
    out = Path(a.out + ".jsonl")
    out.parent.mkdir(parents=True, exist_ok=True)
    ctx = mp.get_context("forkserver")
    with ProcessPoolExecutor(a.workers, mp_context=ctx, initializer=_init) as ex, open(out, "w") as f:
        for idx, e in enumerate(ex.map(_job, jobs, chunksize=2), 1):
            f.write(json.dumps(e, default=float) + "\n")
            if idx % 500 == 0 or idx == len(jobs):
                print(f"{idx}/{len(jobs)}", flush=True)
    print("saved", out, flush=True)


def report(paths: list[str]) -> None:
    eps = [json.loads(line) for p in paths for line in open(p)]
    names = list(dict.fromkeys(e["name"] for e in eps))

    def get(nm, row):
        return [e for e in eps if e["name"] == nm and e["row"] == row]

    print("=== 1. Adversarial & OOD Players (kept, collision, survival/yield) ===")
    print(
        f"{'subject':11s} | post_reverse: rch kept drp1 tug01 res16 auth16 col succ | "
        f"random_walk: kept col surv str | obs_seeker: kept col surv"
    )
    print("-" * 130)
    for nm in names:
        E = get(nm, "post_reverse")
        rv = [e for e in E if e.get("t_rev") is not None]
        kept = 1 - sum(e["outcome"] in ("detach", "drop") for e in E) / len(E)
        drp1 = sum(e.get("drop1s_rev", False) for e in rv) / len(rv) if rv else math.nan
        col = sum(e["outcome"] == "collision" for e in E) / len(E)
        succ = sum(e["success"] for e in E) / len(E)
        t01 = sum(e["dm"]["rev_tug01"] for e in E) / max(sum(e["dm"]["rev_n01"] for e in E), 1)
        r16 = sum(e["dm"]["rev_res16"] for e in E) / max(sum(e["dm"]["rev_n16"] for e in E), 1)
        a16 = sum(e["dm"]["rev_auth16"] for e in E) / max(sum(e["dm"]["rev_n16"] for e in E), 1)

        RW = get(nm, "random_walk")
        rw_k = 1 - sum(e["outcome"] in ("detach", "drop") for e in RW) / len(RW)
        rw_c = sum(e["outcome"] == "collision" for e in RW) / len(RW)
        rw_t = float(np.mean([e["time"] for e in RW]))
        rw_s = float(np.mean([e["strain_n"] for e in RW]))

        OS = get(nm, "obstacle_seeker")
        os_k = 1 - sum(e["outcome"] in ("detach", "drop") for e in OS) / len(OS)
        os_c = sum(e["outcome"] == "collision" for e in OS) / len(OS)
        os_t = float(np.mean([e["time"] for e in OS]))

        print(
            f"{nm:11s} | {len(rv)/len(E):4.2f} {kept:4.2f} {drp1:4.2f}  {t01:4.2f}  {r16:4.2f}   {a16:4.2f}  {col:4.2f} {succ:4.2f} | "
            f"{rw_k:4.2f} {rw_c:4.2f} {rw_t:4.1f} {rw_s:4.1f} | {os_k:4.2f} {os_c:4.2f} {os_t:4.1f}"
        )

    print("\n=== 2. Leader & Keyboard Styles (followed, kept, collision, success) ===")
    print(
        f"{'subject':11s} | orienting: fol kept col succ parAhd | "
        f"v7_long: fol kept col succ | tap_fast: fol kept auth succ | tap_slow: fol kept auth succ"
    )
    print("-" * 135)
    for nm in names:
        def lstat(row):
            E = get(nm, row)
            fol = sum(all(e["sides"][int(j)] == v for j, v in e["forced"].items()) for e in E) / len(E)
            kept = 1 - sum(e["outcome"] in ("detach", "drop") for e in E) / len(E)
            col = sum(e["outcome"] == "collision" for e in E) / len(E)
            succ = sum(e["success"] for e in E) / len(E)
            dis = sum(e.get("dis", 0.0) for e in E)
            auth = sum(e.get("fol", 0.0) for e in E) / dis if dis > 0 else math.nan
            pa = sum(e["dm"]["par_ahead"] for e in E) / max(sum(e["dm"]["mov_n"] for e in E), 1)
            return fol, kept, col, succ, auth, pa

        o = lstat("orienting_leader")
        v7 = lstat("v7_long_press")
        tf = lstat("tap_fast")
        ts = lstat("tap_slow")
        print(
            f"{nm:11s} | {o[0]:4.2f} {o[1]:4.2f} {o[2]:4.2f} {o[3]:4.2f}   {o[5]:4.2f} | "
            f"{v7[0]:4.2f} {v7[1]:4.2f} {v7[2]:4.2f} {v7[3]:4.2f} | "
            f"{tf[0]:4.2f} {tf[1]:4.2f} {tf[4]:4.2f} {tf[3]:4.2f} | "
            f"{ts[0]:4.2f} {ts[1]:4.2f} {ts[4]:4.2f} {ts[3]:4.2f}"
        )


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--key", type=int, default=1)
    r.add_argument("--ckpt", action="append", default=[])
    r.add_argument("--no-refs", action="store_true")
    r.add_argument("--out", required=True)
    r.add_argument("--n", type=int, default=16)
    r.add_argument("--pool", type=int, default=64)
    r.add_argument("--seed", type=int, default=7)
    r.add_argument("--workers", type=int, default=64)
    s = sub.add_parser("score")
    s.add_argument("paths", nargs="+")
    a = ap.parse_args()
    if a.cmd == "run":
        run(a)
    else:
        report(a.paths)


if __name__ == "__main__":
    main()
