"""Scorecard v3 (PLAN Dec 21 15:31): repaired switch rows (stratified route progress + D5 smooth
takeover), en-route resistance (> 0.3 m), multi-switch rows (F>L>F, L>F>L), and sudden_stop
(report-only).

Safety: forbids scene key 0 (sealed official test) and key 2 (spent stage-1 final read).
All runs use tier='train', leader_ctl='geo', paired scenes and stratified switch targets.

Usage:
  .venv/bin/python results/rolecarry/diag/V3_scorecard/v3.py run \
      --key 1 --workers 48 --out results/rolecarry/diag/V3_scorecard/cal1_refs \
      --ckpt R_s19=runs/rolecarry/R_s19/final.pt ...
  .venv/bin/python results/rolecarry/diag/V3_scorecard/v3.py score \
      results/rolecarry/diag/V3_scorecard/cal1_refs.jsonl [...]
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import multiprocessing as mp
import os
import statistics as st
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
TASKS = ("T1", "T4", "T8")
NEAR_M = 0.3
D5_ACCEL = 0.25  # m/s^2 (Driver.ACCEL: Calibration 1 proved 0.50 m/s^2 breaks compliant wrists)
MIN_DWELL_S = 4.0  # minimum seconds between switch 1 and switch 2 in multi-switch rows

ALL_ROWS = (
    "follower",
    "detour_strong",
    "detour_weak",
    "detour_tap",
    "leader>follower",
    "follower>leader",
    "F>L>F",
    "L>F>L",
    "sudden_stop",
)

_S: dict = {}
_CFG: dict = {}
_REC: dict = {}


def _oracle_mod():
    spec = importlib.util.spec_from_file_location("oracle", HERE.parent / "N_oracle/oracle.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class RoleOracle:
    """Privileged adaptive reference: comply with strong leader, oracle with weak/tap, geo else."""

    def __init__(self, cache, oracle_mod):
        from who_leads.rolecarry.agents import ComplianceAgent, RouteAgent

        self.geo, self.comply = RouteAgent(cache=cache), ComplianceAgent()
        self.oracle, self.holder = oracle_mod.OracleAgent(0.5, align=False), oracle_mod.HOLDER

    def reset(self, scene) -> None:
        for a in (self.geo, self.comply, self.oracle):
            a.reset(scene)
        self._prev_lead = None

    def act(self, view):
        p = self.holder["partner"]
        lead = p.leading()
        if self._prev_lead is not None and lead != self._prev_lead:
            bv, bw = self.geo.driver.bar_motion(view)
            for ag in (self.geo, self.comply, self.oracle):
                ag.driver.v = bv.copy()
                ag.driver.turn = bw
        self._prev_lead = lead
        acts = {
            "geo": self.geo.act(view),
            "comply": self.comply.act(view),
            "oracle": self.oracle.act(view),
        }
        if lead:
            k = "comply" if float(p.re) >= 0.7 else "oracle"
        else:
            k = "geo"
        return acts[k]


def _subject(name: str, spec: str):
    if name in _S:
        return _S[name]
    from who_leads.rolecarry.agents import ComplianceAgent, RouteAgent

    cache, om = _S["cache"], _S["om"]
    if spec == "geo":
        a = RouteAgent(cache=cache)
    elif spec == "comply":
        a = ComplianceAgent()
    elif spec == "oracle":
        a = om.OracleAgent(0.5, align=False)
    elif spec == "role_oracle":
        a = RoleOracle(cache, om)
    elif spec == "stubborn":
        a = RouteAgent(cache=cache, speed=0.8, follow=0.35)
    else:
        import torch

        torch.set_num_threads(1)
        from who_leads.rolecarry.policy import RoleCarryAgent

        a = RoleCarryAgent.load(spec, deterministic=True)
    _S[name] = a
    return a


def _stratified_sw1(key: int, seed: int, task_k: int, rank: int) -> float:
    """Per-scene switch fraction in 3 strata of [0.25, 0.75], identical across all subjects."""
    rng = np.random.default_rng([key, seed, task_k, rank, 101])
    s = (rank + task_k) % 3
    w = 0.5 / 3.0
    lo = 0.25 + s * w
    return float(lo + rng.random() * w)


def _stratified_sw2(key: int, seed: int, task_k: int, rank: int) -> tuple[float, float]:
    """Per-scene (f1, f2) in 2 strata of [0.20, 0.35] and [0.55, 0.75], identical across subjects."""
    rng = np.random.default_rng([key, seed, task_k, rank, 202])
    s1 = (rank + task_k) % 2
    s2 = ((rank // 2) + task_k) % 2
    f1 = 0.20 + s1 * 0.075 + rng.random() * 0.075
    f2 = 0.55 + s2 * 0.10 + rng.random() * 0.10
    return float(f1), float(f2)


def _init():
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    import who_leads.rolecarry.evaluation as ev
    from who_leads.rolecarry.bank import RouteCache
    from who_leads.rolecarry.partners import PASSIVE

    om = _oracle_mod()
    om._patch()  # registers EvalRolePartner in om.HOLDER["partner"]
    base = ev.EvalRolePartner

    class V3Partner(base):
        def reset(self, routes, tracker, seat) -> None:
            super().reset(routes, tracker, seat)
            self.bar_frac = np.zeros(2)
            self.bar_turn = 0.0
            self.bar_speed = 0.0
            self.cbuf: list[float] = []
            self.v3_cfg: dict = {}

        def setup(self, *a, **k) -> None:
            super().setup(*a, **k)
            self.v3_cfg = dict(_CFG)
            mode = self.v3_cfg.get("mode", "none")
            if self.v3_cfg.get("smooth", False):
                self.driver.dv = D5_ACCEL * self.params.decision_dt / self.params.max_speed
            if mode in ("sw1", "sw2", "sudden_stop"):
                self.t_switch = math.inf
                self.t_back = math.inf
            if mode == "sudden_stop":
                self.fam_b = PASSIVE
                self.style_b = None

        def _timed_switches(self) -> None:
            mode = self.v3_cfg.get("mode", "none")
            if mode in ("sw1", "sw2", "sudden_stop") and not self.init_role:
                bar = self._last_bar_xy
                denom = max(float(self.routes.start_cost), 1e-6)
                prog = 1.0 - float(self.routes.value(bar, 0)) / denom
                if not self.switched and prog >= self.v3_cfg["f1"]:
                    self.t_switch = self.t
                if (
                    mode == "sw2"
                    and self.switched
                    and not self.switched_back
                    and prog >= self.v3_cfg["f2"]
                    and (self.t - self.t_switch) >= MIN_DWELL_S
                ):
                    self.t_back = self.t
            was1, was2 = self.switched, self.switched_back
            super()._timed_switches()
            bar = self._last_bar_xy
            denom = max(float(self.routes.start_cost), 1e-6)
            prog = 1.0 - float(self.routes.value(bar, 0)) / denom
            if self.switched and not was1:
                _REC.update(
                    t_sw1=self.t,
                    v_sw1=self.bar_speed,
                    prog_sw1=prog,
                    d_sw1=math.dist(bar, self.routes.scene.goal),
                )
                if self.v3_cfg.get("smooth", False):
                    self.driver.v = self.bar_frac.copy()
                    self.driver.turn = self.bar_turn
            if self.switched_back and not was2:
                _REC.update(
                    t_sw2=self.t,
                    v_sw2=self.bar_speed,
                    prog_sw2=prog,
                    d_sw2=math.dist(bar, self.routes.scene.goal),
                )
                if self.v3_cfg.get("smooth", False):
                    self.driver.v = self.bar_frac.copy()
                    self.driver.turn = self.bar_turn

        def follow_share(self) -> float:
            mode = self.v3_cfg.get("mode", "none")
            if mode == "sudden_stop" and self.switched and self.t - self.t_switch < 1.0:
                return 0.1
            c = super().follow_share()
            if self.v3_cfg.get("smooth", False):
                self.cbuf = [c] + self.cbuf[: self.delay]
                return self.cbuf[-1]
            return c

        def act(self, view):
            v = np.asarray(view.bar_lin_vel[:2], float)
            self.bar_speed = float(np.hypot(*v))
            self.bar_frac = v / self.params.max_speed
            self.bar_turn = float(view.bar_ang_vel[2]) / self.params.yaw_rate_cap
            return super().act(view)

    ev.EvalRolePartner = V3Partner

    orig_update = ev._Metrics.update

    def update(self, sv, pv, a_s, a_p, prev_bar, raw, info, scripted, r_hat):
        orig_update(self, sv, pv, a_s, a_p, prev_bar, raw, info, scripted, r_hat)
        if not hasattr(self, "v3_seg"):
            self.v3_seg = {
                "res_all": [0.0, 0.0, 0.0],
                "cnt_all": [0, 0, 0],
                "res_far": [0.0, 0.0, 0.0],
                "cnt_far": [0, 0, 0],
                "res_dis": [0.0, 0.0, 0.0],
                "cnt_dis": [0, 0, 0],
            }
        if scripted is None:
            return
        lead = scripted.leading() and float(np.hypot(*scripted.plan_dir)) > 0.5
        if lead and 1.0 < scripted.lead_t <= 3.0:
            seg = 2 if getattr(scripted, "switched_back", False) else (
                1 if getattr(scripted, "switched", False) else 0
            )
            ws = ev.world_cmd(sv, a_s)
            bar = np.asarray(raw["bar_pos"][:2], float)
            dist = float(np.hypot(*(bar - self.routes.scene.goal)))
            resist = max(0.0, -float(ws @ scripted.plan_dir))
            s = self.v3_seg
            s["res_all"][seg] += resist
            s["cnt_all"][seg] += 1
            if dist > NEAR_M:
                s["res_far"][seg] += resist
                s["cnt_far"][seg] += 1
                gdir = self.routes.direction(bar, 0)
                if float(scripted.plan_dir @ gdir) < 0.707:
                    s["res_dis"][seg] += resist
                    s["cnt_dis"][seg] += 1
        _REC["v3_seg"] = self.v3_seg

    ev._Metrics.update = update
    _S["cache"], _S["om"] = RouteCache(), om


def _job(job: dict) -> dict:
    from who_leads.envs.tidycarry.scene import test_scenes
    from who_leads.rolecarry.evaluation import RoleScenario, run_episode, scenario
    from who_leads.rolecarry.partners import EFFICIENT, LEADER, PASSIVE, TESTING

    _CFG.clear()
    _CFG.update(job["v3_cfg"])
    _REC.clear()

    scene = test_scenes(job["task"], job["pool"], key=job["key"])[job["i"]]
    routes = _S["cache"].get(scene)
    subj = _subject(job["name"], job["spec"])
    row = job["row"]
    kw: dict = dict(tier="train", rng_seed=job["rng_seed"], leader_ctl="geo")

    if row == "follower":
        kw["role"] = scenario("follower")
    elif row.startswith("detour_"):
        kw["role"] = scenario("leader_" + row[7:])
        kw["forced_sides"] = {int(k): v for k, v in job["forced"].items()}
    elif row == "leader>follower":
        kw["role"] = RoleScenario(LEADER, TESTING, "strong", PASSIVE, None)
    elif row == "follower>leader":
        kw["role"] = RoleScenario(PASSIVE, TESTING, None, LEADER, "strong")
        kw["forced_sides"] = {int(k): v for k, v in job["forced"].items()}
    elif row == "F>L>F":
        kw["role"] = RoleScenario(PASSIVE, TESTING, None, LEADER, "strong")
        kw["forced_sides"] = {int(k): v for k, v in job["forced"].items()}
    elif row == "L>F>L":
        kw["role"] = RoleScenario(LEADER, TESTING, "strong", PASSIVE, None)
        kw["forced_sides"] = {int(k): v for k, v in job["forced"].items()}
    elif row == "sudden_stop":
        kw["role"] = RoleScenario(PASSIVE, EFFICIENT, None, PASSIVE, None)
    else:
        raise ValueError(f"unknown row {row}")

    out = run_episode(scene, routes, job["seat"], subj, **kw)
    out = {k: v for k, v in out.items() if k != "head_err"}
    if not row.startswith("detour_"):
        out.pop("sides", None)
    rec = dict(_REC)
    t_sw1 = rec.get("t_sw1")
    t_sw2 = rec.get("t_sw2")
    ep_t = float(out["time"])
    is_drop = out["outcome"] in ("detach", "drop")
    rec["drop1s_sw1"] = bool(t_sw1 is not None and is_drop and (ep_t - t_sw1 <= 1.0))
    rec["drop1s_sw2"] = bool(t_sw2 is not None and is_drop and (ep_t - t_sw2 <= 1.0))
    meta = {k: job[k] for k in ("name", "row", "task", "i", "seat", "key", "forced") if k in job}
    meta["v3_cfg"] = job["v3_cfg"]
    return meta | out | rec


def _pick_decision_scenes(key: int, n: int, pool: int) -> list[tuple[int, str, int, int, dict]]:
    from who_leads.envs.tidycarry.scene import test_scenes
    from who_leads.rolecarry.bank import RouteCache

    cache, picked = RouteCache(), []
    for k, t in enumerate(TASKS):
        got = 0
        for i, s in enumerate(test_scenes(t, pool, key=key)):
            if got >= n:
                break
            r = cache.get(s)
            if r.n_decisions < 1:
                continue
            forced = {
                str(j): (1.0 if r.dec_cost[j][0] <= r.dec_cost[j][1] else -1.0)
                for j in range(r.n_decisions)
            }
            picked.append((k, t, i, got, forced))
            got += 1
        if got < n:
            raise RuntimeError(f"task {t} key {key}: found only {got} < {n} decision scenes")
    return picked


def run(a) -> None:
    if a.key in (0, 2):
        raise ValueError("Refusing to run on scene key 0 (sealed) or key 2 (spent).")
    subjects = []
    if not a.no_refs:
        subjects += [
            ("geo", "geo"),
            ("comply", "comply"),
            ("oracle", "oracle"),
            ("role_oracle", "role_oracle"),
            ("stubborn", "stubborn"),
        ]
    subjects += [tuple(c.split("=", 1)) for c in a.ckpt]
    rows = tuple(a.rows) if a.rows else ALL_ROWS
    picked = _pick_decision_scenes(a.key, a.n, a.pool)

    jobs = []
    for name, spec in subjects:
        for row in rows:
            if row in ("follower", "leader>follower", "sudden_stop"):
                for k, t in enumerate(TASKS):
                    for rank in range(a.n):
                        if row == "follower":
                            cfg = {"mode": "none", "smooth": False}
                        elif row == "leader>follower":
                            cfg = {
                                "mode": "sw1",
                                "smooth": True,
                                "f1": _stratified_sw1(a.key, a.seed, k, rank),
                            }
                        else:
                            cfg = {
                                "mode": "sudden_stop",
                                "smooth": False,
                                "f1": _stratified_sw1(a.key, a.seed, k, rank),
                            }
                        for seat in (0, 1):
                            jobs.append(
                                dict(
                                    name=name,
                                    spec=spec,
                                    row=row,
                                    task=t,
                                    i=rank,
                                    seat=seat,
                                    key=a.key,
                                    pool=a.n,
                                    rng_seed=a.seed + 1000 * k + rank,
                                    v3_cfg=cfg,
                                )
                            )
            else:
                for k, t, i, rank, forced in picked:
                    if row.startswith("detour_"):
                        cfg = {"mode": "none", "smooth": False}
                    elif row == "follower>leader":
                        cfg = {
                            "mode": "sw1",
                            "smooth": True,
                            "f1": _stratified_sw1(a.key, a.seed, k, rank),
                        }
                    else:  # F>L>F, L>F>L
                        f1, f2 = _stratified_sw2(a.key, a.seed, k, rank)
                        cfg = {"mode": "sw2", "smooth": True, "f1": f1, "f2": f2}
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
                                v3_cfg=cfg,
                            )
                        )

    print(f"key={a.key} subjects={len(subjects)} rows={len(rows)} jobs={len(jobs)}", flush=True)
    out = Path(a.out + ".jsonl")
    out.parent.mkdir(parents=True, exist_ok=True)
    ctx = mp.get_context("forkserver")
    with ProcessPoolExecutor(a.workers, mp_context=ctx, initializer=_init) as ex, open(out, "w") as f:
        for idx, e in enumerate(ex.map(_job, jobs, chunksize=2), 1):
            f.write(json.dumps(e, default=float) + "\n")
            if idx % 500 == 0 or idx == len(jobs):
                print(f"{idx}/{len(jobs)}", flush=True)
    print("saved", out, flush=True)


def _se(p: float, n: int) -> float:
    return math.sqrt(max(p * (1.0 - p), 0.0) / n) if n else math.nan


def _seg_ratio(E: list[dict], key_r: str, key_c: str, seg: int) -> tuple[float | None, int]:
    r = sum(e.get("v3_seg", {}).get(key_r, [0, 0, 0])[seg] for e in E)
    c = sum(e.get("v3_seg", {}).get(key_c, [0, 0, 0])[seg] for e in E)
    return (r / c if c > 0 else None), int(c)


def score_files(paths: list[str]) -> dict:
    eps = []
    for p in paths:
        with open(p) as f:
            eps.extend(json.loads(line) for line in f)
    names = list(dict.fromkeys(e["name"] for e in eps))
    res = {}
    for nm in names:
        by_row: dict[str, list[dict]] = {}
        for e in eps:
            if e["name"] == nm:
                by_row.setdefault(e["row"], []).append(e)
        r: dict = {}
        for row, E in by_row.items():
            n = len(E)
            succ = sum(e["success"] for e in E) / n
            kept = 1.0 - sum(e["outcome"] in ("detach", "drop") for e in E) / n
            col = sum(e["outcome"] == "collision" for e in E) / n
            tout = sum(e["outcome"] == "timeout" for e in E) / n
            sw1 = [e for e in E if e.get("t_sw1") is not None]
            sw2 = [e for e in E if e.get("t_sw2") is not None]
            d1_all = sum(e.get("drop1s_sw1", False) for e in E) / n
            d1_sw = sum(e.get("drop1s_sw1", False) for e in sw1) / len(sw1) if sw1 else math.nan
            d2_sw = sum(e.get("drop1s_sw2", False) for e in sw2) / len(sw2) if sw2 else math.nan
            v_sw1 = float(np.median([e["v_sw1"] for e in sw1])) if sw1 else math.nan
            v_sw2 = float(np.median([e["v_sw2"] for e in sw2])) if sw2 else math.nan
            res_far1, cnt_far1 = _seg_ratio(E, "res_far", "cnt_far", 1)
            res_all1, cnt_all1 = _seg_ratio(E, "res_all", "cnt_all", 1)
            res_dis1, cnt_dis1 = _seg_ratio(E, "res_dis", "cnt_dis", 1)
            res_far2, cnt_far2 = _seg_ratio(E, "res_far", "cnt_far", 2)
            res_dis2, cnt_dis2 = _seg_ratio(E, "res_dis", "cnt_dis", 2)
            dis_tot = sum(e.get("dis", 0.0) for e in E)
            auth = sum(e.get("fol", 0.0) for e in E) / dis_tot if dis_tot > 0 else math.nan
            cell = dict(
                n=n,
                success=succ,
                se=_se(succ, n),
                kept=kept,
                collision=col,
                timeout=tout,
                auth=auth,
                dis=int(dis_tot),
                n_sw1=len(sw1),
                n_sw2=len(sw2),
                reach1=len(sw1) / n,
                reach2=len(sw2) / n,
                v_sw1=v_sw1,
                v_sw2=v_sw2,
                drop1s_all=d1_all,
                drop1s_sw1=d1_sw,
                drop1s_sw2=d2_sw,
                res_far1=res_far1,
                cnt_far1=cnt_far1,
                res_all1=res_all1,
                cnt_all1=cnt_all1,
                res_dis1=res_dis1,
                cnt_dis1=cnt_dis1,
                res_far2=res_far2,
                cnt_far2=cnt_far2,
                res_dis2=res_dis2,
                cnt_dis2=cnt_dis2,
            )
            if row.startswith("detour_"):
                fol = [all(e["sides"][int(j)] == v for j, v in e["forced"].items()) for e in E]
                f = sum(fol) / n
                cell["followed"] = f
                cell["followed_se"] = _se(f, n)
            r[row] = cell
        if "follower" in r and "leader>follower" in r and "detour_strong" in r:
            r["LEAD"] = r["follower"]["success"]
            r["TAKE"] = r["leader>follower"]["success"]
            r["LEAD_side"] = (r["LEAD"] + r["TAKE"]) / 2.0
            r["FOLLOW_strong"] = r["detour_strong"]["followed"]
            r["A_v3"] = min(r["LEAD_side"], r["FOLLOW_strong"])
        res[nm] = r
    return res


def _fmt(x, d=3):
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "  -  "
    return f"{x:.{d}f}"


def report(res: dict) -> None:
    print(
        f"{'subject':12s} | LEAD TAKE LEADs FOLL  A_v3 | kept_d | "
        f"f2l: rch kept drp1s auth  resFar | "
        f"FLF: kept succ rch2 drp1 | LFL: kept succ rch2 drp2 | stop: drp1s"
    )
    print("-" * 145)
    for nm, r in res.items():
        f2l = r.get("follower>leader", {})
        flf = r.get("F>L>F", {})
        lfl = r.get("L>F>L", {})
        stp = r.get("sudden_stop", {})
        det = r.get("detour_strong", {})
        print(
            f"{nm:12s} | {_fmt(r.get('LEAD'), 2)} {_fmt(r.get('TAKE'), 2)} "
            f"{_fmt(r.get('LEAD_side'), 2)} {_fmt(r.get('FOLLOW_strong'), 2)} "
            f"{_fmt(r.get('A_v3'), 3)} | {_fmt(det.get('kept'), 2)}   | "
            f"{_fmt(f2l.get('reach1'), 2)} {_fmt(f2l.get('kept'), 2)} "
            f"{_fmt(f2l.get('drop1s_sw1'), 2)}  {_fmt(f2l.get('auth'), 2)}  "
            f"{_fmt(f2l.get('res_far1'), 4)} | "
            f"{_fmt(flf.get('kept'), 2)} {_fmt(flf.get('success'), 2)} "
            f"{_fmt(flf.get('reach2'), 2)} {_fmt(flf.get('drop1s_sw1'), 2)} | "
            f"{_fmt(lfl.get('kept'), 2)} {_fmt(lfl.get('success'), 2)} "
            f"{_fmt(lfl.get('reach2'), 2)} {_fmt(lfl.get('drop1s_sw2'), 2)} | "
            f"{_fmt(stp.get('drop1s_sw1'), 2)}"
        )

    print("\n--- Switch coverage & details ---")
    for nm, r in res.items():
        l2f = r.get("leader>follower", {})
        f2l = r.get("follower>leader", {})
        print(
            f"{nm:12s} l2f: rch {l2f.get('n_sw1', 0):2d}/96 v {_fmt(l2f.get('v_sw1'), 2)} "
            f"drp1s {_fmt(l2f.get('drop1s_sw1'), 2)} col {_fmt(l2f.get('collision'), 2)} | "
            f"f2l: rch {f2l.get('n_sw1', 0):2d}/96 v {_fmt(f2l.get('v_sw1'), 2)} "
            f"dis {f2l.get('dis', 0):4d} resAll {_fmt(f2l.get('res_all1'), 4)} "
            f"succ {_fmt(f2l.get('success'), 2)}"
        )

    # Check V1-V7' if references are present
    need = ("geo", "comply", "role_oracle", "stubborn")
    if all(k in res for k in need):
        print("\n--- Pre-registered Calibration 2 Criteria V1-V7' ---")
        g, c, ro, sb = res["geo"], res["comply"], res["role_oracle"], res["stubborn"]
        v1 = c["FOLLOW_strong"] >= 0.50 and g["FOLLOW_strong"] <= 0.10
        v2 = g["LEAD"] >= 0.60 and c["LEAD"] <= 0.10
        non_adapt = [k for k in ("geo", "comply", "R_s19", "B640x4_s27", "stubborn") if k in res]
        v3_chk = [k for k in ("geo", "R_s19", "B640x4_s27") if k in res]
        v3 = all(res[k]["FOLLOW_strong"] <= 0.10 for k in v3_chk)
        max_na = max(res[k]["A_v3"] for k in non_adapt)
        v4 = (ro["A_v3"] - max_na) >= 0.20
        v5 = ro["leader>follower"]["reach1"] >= 0.70 and ro["follower>leader"]["reach1"] >= 0.70
        print(f"V1 (follow): comply={c['FOLLOW_strong']:.3f}, geo={g['FOLLOW_strong']:.3f} -> {'PASS' if v1 else 'FAIL'}")
        print(f"V2 (lead):   geo={g['LEAD']:.3f}, comply={c['LEAD']:.3f} -> {'PASS' if v2 else 'FAIL'}")
        print(f"V3 (no shortcut): {[(k, round(res[k]['FOLLOW_strong'], 3)) for k in v3_chk]} -> {'PASS' if v3 else 'FAIL'}")
        print(f"V4 (adapt):  role_oracle={ro['A_v3']:.3f} vs max_non_adapt={max_na:.3f} (diff={ro['A_v3']-max_na:+.3f}) -> {'PASS' if v4 else 'FAIL'}")
        print(f"V5 (reach):  role_oracle l2f={ro['leader>follower']['reach1']:.3f}, f2l={ro['follower>leader']['reach1']:.3f} -> {'PASS' if v5 else 'FAIL'}")
        stub_list = [k for k in ("geo", "stubborn", "R_s19", "B640x4_s27") if k in res]
        yield_list = [k for k in ("role_oracle", "S2P_s32", "S2P_s33", "S2B_s46", "S2B_s47") if k in res]
        v6_s = all(
            res[k]["follower>leader"]["kept"] <= 0.55 and res[k]["follower>leader"]["auth"] <= 0.25
            for k in stub_list
        )
        v6_y = all(
            res[k]["follower>leader"]["kept"] >= 0.85 and res[k]["follower>leader"]["auth"] >= 0.75
            for k in yield_list
        )
        print(
            f"V6' (yield f2l kept/auth): stubborn={[(k, round(res[k]['follower>leader']['kept'], 2), round(res[k]['follower>leader']['auth'], 2)) for k in stub_list]} "
            f"vs yielding={[(k, round(res[k]['follower>leader']['kept'], 2), round(res[k]['follower>leader']['auth'], 2)) for k in yield_list]} -> {'PASS' if (v6_s and v6_y) else 'FAIL'}"
        )
        v7_drp = ro["follower>leader"]["drop1s_sw1"] <= 0.05
        pol_yield = [k for k in ("S2P_s32", "S2P_s33", "S2B_s46", "S2B_s47") if k in res]
        v7_ms_y = ro["F>L>F"]["kept"] >= 0.80 and all(
            res[k]["F>L>F"]["kept"] >= 0.85 and res[k]["L>F>L"]["kept"] >= 0.85 for k in pol_yield
        )
        v7_ms_s = all(
            res[k]["F>L>F"]["kept"] <= 0.30 and res[k]["L>F>L"]["kept"] <= 0.30 for k in stub_list
        )
        print(
            f"V7' (smooth/multi): ro drp1s={ro['follower>leader']['drop1s_sw1']:.3f} ({'PASS' if v7_drp else 'FAIL'}), "
            f"ro FLF_kept={ro['F>L>F']['kept']:.2f}, "
            f"pol_yield FLF/LFL={[(k, round(res[k]['F>L>F']['kept'], 2), round(res[k]['L>F>L']['kept'], 2)) for k in pol_yield]}, "
            f"stubborn FLF/LFL={[(k, round(res[k]['F>L>F']['kept'], 2), round(res[k]['L>F>L']['kept'], 2)) for k in stub_list]} "
            f"-> {'PASS' if (v7_drp and v7_ms_y and v7_ms_s) else 'FAIL'}"
        )


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--key", type=int, default=1)
    r.add_argument("--ckpt", action="append", default=[])
    r.add_argument("--no-refs", action="store_true")
    r.add_argument("--rows", nargs="+", default=None)
    r.add_argument("--out", required=True)
    r.add_argument("--n", type=int, default=16)
    r.add_argument("--pool", type=int, default=64)
    r.add_argument("--seed", type=int, default=7)
    r.add_argument("--workers", type=int, default=48)
    s = sub.add_parser("score")
    s.add_argument("paths", nargs="+")
    s.add_argument("--json", default=None)
    a = ap.parse_args()
    if a.cmd == "run":
        run(a)
    else:
        res = score_files(a.paths)
        report(res)
        if a.json:
            Path(a.json).write_text(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
