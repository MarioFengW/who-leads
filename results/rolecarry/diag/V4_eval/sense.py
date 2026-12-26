"""Evaluation v4, part C (docs/rolecarry/EVAL_V4.md section 4): does the policy act on what it feels?

From the press at t0 on, chosen observation groups are replaced by those of a donor episode (same
scene, seat, policy and sensor noise, but another partner). Up to t0 both episodes are identical.

  .venv/bin/python results/rolecarry/diag/V4_eval/sense.py run --workers 11 --subjects P3S_s72 --out NAME
  .venv/bin/python results/rolecarry/diag/V4_eval/sense.py score NAME
"""

from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import v4  # noqa: E402

FORCE = np.r_[20:26, 93:160]  # own wrist wrench now, its 1.2 s history and its traces
MOTION = np.r_[2:5, 14:20]  # own base velocity, bar velocity
GROUPS = {"force": FORCE, "motion": MOTION, "both": np.r_[FORCE, MOTION]}
READ = 3.0  # s after t0


def episode(name, scene, routes, seat, press: bool, t0, d, donor=None, idx=None, noise=None):
    """One episode to t0 + READ. `t0` None: find it (role-cycle trigger). Returns its log and the
    observations the policy built from its own senses (before any swap)."""
    from who_leads.envs.tidycarry import Params, TidyCarryEnv
    from who_leads.envs.tidycarry.obs import robot_view
    from who_leads.rolecarry.demo3d import KeyboardDriver

    p = Params()
    env = TidyCarryEnv(scene.task, p)
    env.reset(scene=scene)
    if noise is not None:
        env._noise_rng = np.random.default_rng([noise, 977])
        env._draw_noise()
    raw = env.raw_state()
    agent = v4.learner(name).a
    agent.reset(scene)
    kb = KeyboardDriver(p)
    kb.reset()
    seen, log, n, t, out = [], [], 0, 0.0, None
    build = type(agent.features).observe.__get__(agent.features)

    def observe(view):
        o = build(view)
        seen.append(o.copy())
        if donor is not None and t0 is not None and t >= t0 - 1e-6 and n < len(donor):
            o = o.copy()
            o[idx] = donor[n][idx]
        return o

    agent.features.observe = observe
    st = v4.State()
    st.routes, st.scene = routes, scene
    try:
        while out is None and (t0 is None or t < t0 + READ - 1e-6):
            sv, pv = robot_view(raw, seat), robot_view(raw, 1 - seat)
            st.t, st.bar = t, np.asarray(raw["bar_pos"][:2], float)
            st.bv = np.asarray(raw["bar_vel"][:2], float)
            if t0 is None and v4.ready(st, 0.25, 0.25, -1e9):
                t0, g = t, v4.route_dir(st)
                m = np.array((-g[1], g[0]))
                d = m if routes.clearance(st.bar + 1.2 * m) > routes.clearance(st.bar - 1.2 * m) else -m
            on = press and t0 is not None and t >= t0 - 1e-6
            a_p = kb.act(pv, v4.keys(d) if on else v4.keys())
            a_s = np.clip(np.asarray(agent.act(sv), float), -1, 1)
            A = np.zeros((2, 3))
            A[seat], A[1 - seat] = a_s, a_p
            _, _, te, tr, info = env.step(A)
            raw = env.raw_state()
            if t0 is not None and t >= t0 - 1e-6:
                g = v4.route_dir(st)
                w = v4.world(sv, a_s)
                log.append((t - t0, float(w @ d), float(w @ g), *st.bar, float(agent.role()[0])))
            n, t = n + 1, round(t + p.decision_dt, 4)
            if te or tr:
                out = info["outcome"]
    finally:
        del agent.features.observe
    L = np.array(log) if log else np.zeros((1, 6))
    ty = v4.first_run(L[:, 1] > 0.35, L[:, 0])
    torn = out == "detach"
    # registered: a yield is read from the command alone; `torn` is reported next to it
    return dict(yielded=ty is not None, yield_s=ty if ty is not None else READ,
                shift=float((L[-1, 3:5] - L[0, 3:5]) @ d) if d is not None else None, lead=float(L[:, 2].mean()),
                along=float(L[:, 1].mean()), role=float(L[-25:, 5].mean()), torn=torn, n=len(L)), seen, t0, d


def job(j) -> list[dict]:
    from who_leads.envs.tidycarry import scene as sc_mod

    name, task, i, seat = j
    sc = sc_mod.test_scenes(task, 16, key=1)[i]
    ro = v4._S["cache"].get(sc)
    base = dict(name=name, task=task, i=i, seat=seat)
    calm, o_calm, t0, d = episode(name, sc, ro, seat, False, None, None)
    if t0 is None:
        return []
    out = [base | dict(cond="passive", feed="own") | calm]
    hit, o_hit, _, _ = episode(name, sc, ro, seat, True, t0, d)
    k = int(round(t0 / 0.04))
    same = bool(all(np.array_equal(a, b) for a, b in zip(o_calm[: k + 1], o_hit[: k + 1], strict=True)))
    out.append(base | dict(cond="press", feed="own", same_before_t0=same) | hit)
    _, o_other, _, _ = episode(name, sc, ro, seat, False, t0, d, noise=4242 + i)
    for g, idx in GROUPS.items():
        out.append(base | dict(cond="press", feed=f"calm {g}") | episode(name, sc, ro, seat, True, t0, d, o_calm, idx)[0])
        out.append(base | dict(cond="passive", feed=f"press {g}") | episode(name, sc, ro, seat, False, t0, d, o_hit, idx)[0])
        out.append(base | dict(cond="passive", feed=f"other-noise {g}") | episode(name, sc, ro, seat, False, t0, d, o_other, idx)[0])
    return out


def score(names) -> None:
    E = [json.loads(x) for n in names for x in open(HERE / f"{n}.jsonl")]
    rng = np.random.default_rng(0)
    print("inputs identical up to t0:", sum(e["same_before_t0"] for e in E if "same_before_t0" in e), "of", sum("same_before_t0" in e for e in E))
    for a in dict.fromkeys(e["name"].rsplit("_s", 1)[0] for e in E):
        X = [e for e in E if e["name"].startswith(a + "_s")]
        T = {(e["name"], e["task"], e["i"], e["seat"], e["cond"], e["feed"]): e for e in X}
        ks = sorted({k[:4] for k in T})
        seeds = sorted({k[0] for k in ks})
        sc = sorted({k[1:3] for k in ks})
        at = lambda c, f: [T[(*k, c, f)] for k in ks]  # noqa: E731
        print(f"\n{a}: {len(ks)} episodes per condition")
        for c, f in dict.fromkeys((e["cond"], e["feed"]) for e in X):
            Y = at(c, f)
            print(f"  {c:8s} feels: {f:20s} yields {np.mean([e['yielded'] for e in Y]):.2f}  yield time {np.mean([e['yield_s'] for e in Y]):.2f}  shift {np.mean([e['shift'] for e in Y]):+.2f} m  command along route {np.mean([e['lead'] for e in Y]):.2f}  role head {np.mean([e['role'] for e in Y]):.2f}  torn {np.mean([e['torn'] for e in Y]):.2f}")
        calm = np.array([e["shift"] for e in at("passive", "own")])
        hit = np.array([e["shift"] for e in at("press", "own")])
        full = np.array([e["yielded"] for e in at("press", "own")])
        lead0 = np.array([e["lead"] for e in at("passive", "own")])

        def ci(fn):
            r = []
            for _ in range(2000):
                s = [seeds[z] for z in rng.integers(0, len(seeds), len(seeds))]
                q = [sc[z] for z in rng.integers(0, len(sc), len(sc))]
                ix = [z for sd in s for c in q for z, k in enumerate(ks) if k[0] == sd and k[1:3] == c]
                r.append(fn(np.array(ix)))
            return np.round(np.nanpercentile(r, [2.5, 97.5]), 2).tolist()

        for g in GROUPS:
            sw = at("press", f"calm {g}")
            s, y = np.array([e["shift"] for e in sw]), np.array([e["yielded"] for e in sw])
            ld = np.array([e["lead"] for e in at("passive", f"other-noise {g}")])
            rv = np.array([e["shift"] for e in at("passive", f"press {g}")])
            still = lambda z, y=y: float((y & full)[z].sum() / max(full[z].sum(), 1))  # noqa: E731
            cut = lambda z, s=s: float(1 - (s - calm)[z].mean() / (hit - calm)[z].mean())  # noqa: E731
            ctl = lambda z, ld=ld: float(ld[z].mean() / lead0[z].mean() - 1)  # noqa: E731
            made = lambda z, rv=rv: float((rv - calm)[z].mean() / (hit - calm)[z].mean())  # noqa: E731
            al = np.arange(len(ks))
            print(f"  swap {g:6s}: still yields {still(al):.2f} {ci(still)} | sideways movement cut by {cut(al):.0%} {ci(cut)} | control: command along route {ctl(al):+.0%} {ci(ctl)} | fed a press that is not there: {made(al):.0%} of the real shift {ci(made)}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("run", "score"))
    ap.add_argument("names", nargs="*")
    ap.add_argument("--subjects", nargs="+")
    ap.add_argument("--workers", type=int, default=11)
    ap.add_argument("--out")
    a = ap.parse_args()
    if a.cmd == "score":
        return score(a.names)
    J = [(n, t, i, s) for t in v4.TASKS for i in range(4) for n in a.subjects for s in (0, 1)]
    out, t0 = HERE / f"{a.out}.jsonl", time.time()
    with ProcessPoolExecutor(a.workers, mp_context=mp.get_context("spawn"), initializer=v4.init) as ex:
        E = [e for r in ex.map(job, J) for e in r]
    out.write_text("".join(json.dumps(e, default=float) + "\n" for e in E))
    print(f"{out.name}: {len(E)} episodes, {time.time() - t0:.0f} s; no trigger in {len(J) - sum(e['cond'] == 'press' and e['feed'] == 'own' for e in E)}")
    assert math.isfinite(len(E))


if __name__ == "__main__":
    main()
