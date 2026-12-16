"""Cross-seed (two-spec) copy of sidetold_eval.py: end0 runs SPEC0, end1 runs SPEC1; everything else (conditions,
scenes, env seeds, side judging) is unchanged. Per-trip rows add told_run (the spec of the told end, or "both"/"none")
and keep post_lat_m (the post's lateral offset from the start-goal line, so a near-tie subset can be split later).
Summary adds "told_share": per told run, passes on the told side / passes past the post, over one-told trips.
The per-condition "success" count no longer double counts (the original added it from both the outcome and the
success field).

usage: sidetold_cross_eval.py SPEC0 SPEC1 OUT.json --n 64 --eval-key 20261717 --workers W --fig OUT.png

Original docstring:
Eval-only side-told test (One-Post, BLOCKED scenes): does a model trained with sb3_pair --side-told pass the
post on the side it is told, when only one Mover is told (the other has to follow through the Bar)?

Both Movers run the same saved policy (deterministic). The play z (pass LEFT or RIGHT of the post, as seen
travelling start -> goal: onepost.line_frame / onepost.passing_side) is written into the told Movers' input slot
(cocarry.sidetold.SIDE_INDEX, +1 left / -1 right; untold = 0) every decision. No wrong-side ending here: every
episode runs to its natural end, and the side is judged from the Bar path (onepost.passing_side).

Each of --n BLOCKED scenes from onepost.eval_scenes(2n, key) runs under 7 conditions, same scene and env seed:
z in {left, right} x told in {end0, end1, both}, plus none (nobody told). Reported per condition and z: success,
passing side, share passing on side z (on_z), success on side z (z_success), crashes and timeouts; split by z and
by which end is told. Figure: Bar paths of 4 random rollouts per (z, told) and of the none-told control.

usage: sidetold_eval.py RUN_DIR[:STEPS] OUT.json [--n 32] [--eval-key 20261917] [--workers 1] [--fig OUT.png]
"""
import argparse
import json
import sys
from collections import defaultdict
from multiprocessing import get_context
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sb3_pair import FAILURES, PairEnv, agreed_obs_features, vecnorm_side_told  # noqa: E402
from sb3_stranger_eval import Seat, enable_fast_act, load, time_left  # noqa: E402

from cocarry import onepost as op  # noqa: E402
from cocarry import sidetold  # noqa: E402

SIDETOLD_EVAL_KEY = 20261917  # fresh: not in any branch, the run ledger or the scratch tree on Dec 16
FORBIDDEN_KEYS = (20261216, 915001, 20261223, 20261777, 20261999, 20261917)  # test, diag-9, reserved, nudge, zoo, sidetold
TOLD = {"end0": (True, False), "end1": (False, True), "both": (True, True), "none": (False, False)}
CONDITIONS = [(c, z) for z in ("left", "right") for c in ("end0", "end1", "both")] + [("none", None)]

_AGENT = {}


def check_key(key: int) -> int:
    if int(key) in FORBIDDEN_KEYS:
        raise ValueError(f"eval key {key} is forbidden here (used or reserved: {FORBIDDEN_KEYS})")
    return int(key)


def _init(specs):
    import torch

    torch.set_num_threads(1)
    _AGENT["a"] = [load(s) for s in specs]
    for ag in _AGENT["a"]:
        enable_fast_act(ag)  # same actions, less per-decision overhead
    _AGENT["specs"] = list(specs)


def check_pair(agents):
    holds = {getattr(a, "action_hold", 1) for a in agents}
    if len(holds) != 1:
        raise ValueError(f"the two ends were trained with different action_hold {holds}")
    for f in ("post_range", "post_fade", "post_geometry", "blank_parked", "time_obs", "frame_history"):
        vals = [getattr(a, f, None) for a in agents]
        if repr(vals[0]) != repr(vals[1]):
            raise ValueError(f"the two ends differ in {f}: {vals}")
    return holds.pop()


def run_one(job):
    cond, z, k, scene_t, env_seed = job
    sc = op.Scene(*scene_t)
    agents = _AGENT["a"]
    specs = _AGENT["specs"]
    told = TOLD[cond]
    zv = sidetold.SIDES[z] if z else 0.0
    env = PairEnv(env_seed, 4.8, 0.25, 1.0, info_mode="both", task="onepost", start_goal=sc.as_tuple(),
                  action_hold=check_pair(agents), side_told=(zv, *told), **agreed_obs_features(agents))
    seats = [Seat(agents[0]), Seat(agents[1])]
    obs, _ = env.reset()
    bar = [list(map(float, env.lane.env.telemetry().bar_pose[:2]))]
    steps = 0
    while True:
        left = time_left(env)
        action = np.stack([seats[i].act(obs[i], left) for i in range(2)])
        obs, _, term, trunc, info = env.step(action)
        steps += 1
        bar.append([float(v) for v in env.last_bar_xy])
        if term or trunc:
            break
    bar = np.asarray(bar)
    outcome = info["outcome"]
    clean = outcome not in FAILURES
    pside = op.passing_side(sc, bar)
    d = float(np.linalg.norm(bar[-1] - np.asarray(sc.goal)))
    told_run = specs[0] if cond == "end0" else specs[1] if cond == "end1" else cond
    return {"cond": cond, "z": z, "k": k, "told_run": told_run, "outcome": outcome, "success": int(outcome == "success"),
            "ok25": int(clean and d <= 0.25), "pass_side": pside, "passage_side": pside if clean else None,
            "on_z": int(z is not None and pside == z), "z_success": int(outcome == "success" and z is not None
                                                                        and pside == z),
            "decisions": steps, "radius": sc.radius, "trip": sc.trip,
            "post_lat_m": round(float(op.line_frame(sc, np.asarray(sc.post)[None])[1][0]), 3),
            "scene": list(map(float, sc.as_tuple())),
            "path": [[round(x, 3), round(y, 3)] for x, y in bar[::3].tolist() + [bar[-1].tolist()]]}


def summarize(rows):
    out = defaultdict(lambda: defaultdict(int))
    for r in rows:
        keys = [f"{r['cond']} {r['z'] or '-'}", f"{r['cond']} ALL"]
        if r["cond"] in ("end0", "end1"):
            keys.append(f"one {r['z']}")
            keys.append("one ALL")
        for key in keys:
            t = out[key]
            t["n"] += 1
            t[r["outcome"]] += 1
            for f in ("ok25", "on_z", "z_success"):  # "success" is already counted via the outcome
                t[f] += r[f]
            t["pass_" + (r["pass_side"] or "none")] += 1
    res = {}
    for key, t in sorted(out.items()):
        t = dict(t)
        for f in ("success", "collision", "detach", "drop", "timeout", "pass_left", "pass_right", "pass_none"):
            t.setdefault(f, 0)
        t["share_on_z"] = round(t["on_z"] / t["n"], 3)
        res[key] = t
    return res


def markdown(summary, meta):
    head = (f"Side-told test: {meta['model']}  key {meta['eval_key']}  {meta['n']} BLOCKED scenes x 7 conditions "
            f"(model trained with --side-told {meta['side_told']})")
    cols = "| told | z | n | success | on side z | success on z | collision | detach | timeout | passed L / R / none |"
    lines = [head, "", cols, "|---|---|---|---|---|---|---|---|---|---|"]
    order = [(c, z) for c in ("end0", "end1", "one", "both") for z in ("left", "right", "ALL")] + [("none", "-")]
    for c, z in order:
        t = summary.get(f"{c} {z}")
        if not t:
            continue
        zcol = "-" if c == "none" else z
        on = "-" if c == "none" else f"{t['on_z']} ({100 * t['share_on_z']:.0f}%)"
        zs = "-" if c == "none" else str(t["z_success"])
        lines.append(f"| {c} | {zcol} | {t['n']} | {t['success']} | {on} | {zs} | {t['collision']} | "
                     f"{t['detach']} | {t['timeout']} | {t['pass_left']} / {t['pass_right']} / {t['pass_none']} |")
    lines.append("")
    lines.append("one = end0 and end1 together (exactly one Mover told). none = nobody told (the model's own habit).")
    return "\n".join(lines) + "\n"


def figure(rows, path, seed=0):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rng = np.random.default_rng(seed)
    groups = [("end0", "left"), ("end1", "left"), ("end0", "right"), ("end1", "right"), ("both", "left"),
              ("both", "right"), ("none", None)]
    fig, axes = plt.subplots(len(groups), 4, figsize=(16, 3.4 * len(groups)), squeeze=False)
    for gi, (cond, z) in enumerate(groups):
        pool = [r for r in rows if r["cond"] == cond and r["z"] == z]
        pick = rng.choice(len(pool), size=min(4, len(pool)), replace=False) if pool else []
        for j in range(4):
            ax = axes[gi, j]
            if j >= len(pick):
                ax.axis("off")
                continue
            r = pool[int(pick[j])]
            sc = op.Scene(tuple(r["scene"][:2]), tuple(r["scene"][2:4]), tuple(r["scene"][4:6]), r["scene"][6],
                          "BLOCKED")
            a, lat = op.line_frame(sc, np.asarray(r["path"]))
            pa, pl = op.line_frame(sc, np.asarray(sc.post)[None])
            ax.add_patch(plt.Circle((pa[0], pl[0]), sc.radius, color="0.6"))
            ax.plot([0, sc.trip], [0, 0], ":", color="0.5", lw=1)
            ax.plot(a, lat, "-", color="tab:blue", lw=2)
            if z is not None:
                ax.annotate("", xy=(0, 0.5 * sidetold.SIDES[z]), xytext=(0, 0),
                            arrowprops={"arrowstyle": "->", "color": "tab:red", "lw": 2})
            ax.plot(0, 0, "o", color="green", ms=8)
            ax.plot(sc.trip, 0, "*", color="purple", ms=14)
            ax.set_aspect("equal")
            ax.set_xlim(-0.8, sc.trip + 0.8)
            ax.set_ylim(-1.8, 1.8)
            ttl = "nobody told" if z is None else f"told {cond}: {z.upper()}"
            ax.set_title(f"{ttl} | k{r['k']}\n{r['outcome']}, passed {r['pass_side']}", fontsize=9)
    fig.suptitle("Side-told test, Bar centre paths in the start->goal frame (start green dot, goal star, LEFT of "
                 "travel = up; red arrow = told side; grey disc = post)", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=80)


def build_jobs(n, key):
    check_key(key)
    scenes = [sc for sc in op.eval_scenes(2 * n, key=key) if sc.label == "BLOCKED"][:n]
    jobs = []
    for cond, z in CONDITIONS:
        for k, sc in enumerate(scenes):
            env_seed = key * 1000 + 2 * k  # 2k = the BLOCKED scene's own draw index in eval_scenes
            jobs.append((cond, z, k, (sc.start, sc.goal, sc.post, sc.radius, sc.label), env_seed))
    return jobs


def main():
    p = argparse.ArgumentParser()
    p.add_argument("spec0", help="end0: RUN_DIR or RUN_DIR:STEPS")
    p.add_argument("spec1", help="end1: RUN_DIR or RUN_DIR:STEPS")
    p.add_argument("out")
    p.add_argument("--n", type=int, default=32, help="BLOCKED scenes (each runs 7 conditions)")
    p.add_argument("--eval-key", type=int, default=SIDETOLD_EVAL_KEY)
    p.add_argument("--workers", type=int, default=1,
                   help="1 (default) = single process, no pool (the rule for local runs); >1 only on lab hosts")
    p.add_argument("--fig", help="PNG path (default: OUT with .png)")
    a = p.parse_args()
    if a.n < 1:
        p.error("--n must be >= 1")
    try:
        check_key(a.eval_key)
    except ValueError as e:
        p.error(str(e))
    specs = (a.spec0, a.spec1)
    import torch

    # One torch thread BEFORE the parent's first torch op (load builds the policy: orthogonal init runs
    # multi-threaded LAPACK). Otherwise the parent starts an OpenMP thread team, the forked pool workers
    # inherit its state without its threads, and their own load deadlocks in orthogonal_ (seen on a
    # laptop without OMP_NUM_THREADS=1). Lab launches already export OMP_NUM_THREADS=1, so same numbers.
    torch.set_num_threads(1)
    agents = [load(s) for s in specs]  # fail here, not in every worker
    frac = []
    for s, ag in zip(specs, agents):
        f = vecnorm_side_told(ag.venv, s)
        if not f:
            p.error(f"{s} was not trained with --side-told (its side input was never seen; use onepost_eval)")
        frac.append(f)
    try:
        check_pair(agents)
        agreed_obs_features(agents)
    except ValueError as e:
        p.error(str(e))
    jobs = build_jobs(a.n, a.eval_key)
    if a.workers <= 1:
        _init(specs)
        rows = [run_one(j) for j in jobs]
    else:
        with get_context("fork").Pool(a.workers, initializer=_init, initargs=(specs,)) as pool:
            rows = pool.map(run_one, jobs, chunksize=2)
    summary = summarize(rows)
    told_share = {}
    for r in rows:
        if r["cond"] not in ("end0", "end1"):
            continue
        for key in (f"{r['cond']} told={r['told_run']}", f"told={r['told_run']}"):
            t = told_share.setdefault(key, {"trips": 0, "passes": 0, "told_side": 0, "no_pass": 0, "success": 0})
            t["trips"] += 1
            t["success"] += r["success"]
            if r["pass_side"] is None:
                t["no_pass"] += 1
            else:
                t["passes"] += 1
                t["told_side"] += r["on_z"]
    for t in told_share.values():
        t["share"] = round(t["told_side"] / t["passes"], 3) if t["passes"] else None
        t["no_pass_rate"] = round(t["no_pass"] / t["trips"], 3)
    meta = {"model": f"{a.spec0} + {a.spec1}", "spec0": a.spec0, "spec1": a.spec1, "eval_key": a.eval_key,
            "n": a.n, "side_told": frac, "told_share": told_share}
    md = markdown(summary, meta)
    md += "\nTold-side share over one-told trips (passes on told side / passes past the post):\n"
    for key, t in sorted(told_share.items()):
        md += (f"- {key}: {t['told_side']}/{t['passes']} = {t['share']}  no-pass {t['no_pass']}/{t['trips']}  "
               f"success {t['success']}\n")
    print(md, flush=True)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({**meta, "summary": summary, "rows": rows}) + "\n")
    out.with_suffix(".md").write_text(md)
    figure(rows, a.fig or str(out.with_suffix(".png")))


if __name__ == "__main__":
    main()
