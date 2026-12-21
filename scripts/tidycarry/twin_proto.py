"""Prototype of team proposal C1 (sight twins), no training: frozen models in self-play on held-out
twin pairs (twins.py), every pair x both twins x 2 mirror choices x 4 sight settings.

    python scripts/tidycarry/twin_proto.py OUT.json NAME=MODEL.zip [NAME2=MODEL2.zip ...] \
        [--n 64] [--jobs 8] [--start 0]

Each model plays with itself (one network per seat, each with its own Reader), under the spec v3
rules (scenes.run_params(cfg, "spec")). Pairs: the first --n kept held-out pairs (seeds
16 k, k > --start; twins.heldout_pairs). Mirror choice: "plain" (both seats as trained) or "m1"
(seat 1 plays through the left-right mirror, as a self-mirror trip). Sight settings, ranges of
(seat 0, seat 1) with R = the rules' obstacle range (4 m): both (R, R), s0 (R, 0), s1 (0, R),
none (0, 0). n = 64 gives 64 x 2 x 2 x 4 = 1024 trips per model.

Per trip (OUT.json "trips"): outcome, success, post_side (analyze_run.post_side of the bar centre
at every decision: "left", "right" or "not_reached"), short_side (the side of the twin's shortest
verified route), took_short, first_contact_s, and for each seat the mean commanded sideways
velocity toward the short side (m/s, the translational part of its command in the world, on the
unit normal of the start-goal line that points to the short side) over the decisions before the
first contact or before the bar centre reaches the post's foot on the line, whichever comes
first (cmd_short_s0 / cmd_short_s1; None if there is no such decision).

Per model and sight setting (OUT.json "summary", also printed), over pair x mirror units:
- both_completed: share of units with both twins successful;
- both_short: share with both twins successful by their shorter side;
- route_change: share where both twins reached the post and passed it on different sides;
- blind_cmd_short / seeing_cmd_short (s0, s1 only): mean of the blind / seeing seat's sideways
  command toward the short side (positive = the right way);
- success: share of trips.
Drop rule of the proposal, reported as "drop_flags" per model (never decided here): "both" sight
both_completed below 0.5, or route_change below 0.25 ("rarely changes route"; 0.25 chosen here).
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import multiprocessing as mp
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "src"))

from analyze_run import post_side  # noqa: E402
from cross_eval import ModelSeat, policy_obs  # noqa: E402
from scenes import run_params  # noqa: E402
from twins import heldout_pairs  # noqa: E402

from who_leads.envs.tidycarry.env import TidyCarryEnv  # noqa: E402

SIGHTS = ("both", "s0", "s1", "none")
MIRRORS = ("plain", "m1")


def sight_ranges(sight: str, r: float) -> tuple[float, float]:
    return {"both": (r, r), "s0": (r, 0.0), "s1": (0.0, r), "none": (0.0, 0.0)}[sight]


def short_normal(scene) -> np.ndarray:
    """Unit normal of the start-goal line pointing to the scene's short side."""
    s, g = np.asarray(scene.start_center, float), np.asarray(scene.goal, float)
    d = (g - s) / np.linalg.norm(g - s)
    left = np.array((-d[1], d[0]))
    return left if scene.meta["short_side"] == "left" else -left


def command_world(act: np.ndarray, bar_yaw: float, seat: int, max_speed: float) -> np.ndarray:
    """The translational part of a seat's (forward, left, turn) command in the world (m/s), as
    env._set_targets turns it into a grasp velocity (seat 1's frame is turned by pi)."""
    th = bar_yaw + (math.pi if seat == 1 else 0.0)
    c, s = math.cos(th), math.sin(th)
    ax, ay = float(np.clip(act[0], -1, 1)), float(np.clip(act[1], -1, 1))
    return max_speed * np.array((ax * c - ay * s, ax * s + ay * c))


def play_trip(seats, env: TidyCarryEnv, scene, mirror: str) -> dict:
    p = env.params
    obs, info = env.reset(scene=scene)
    seats[0].mirrored, seats[1].mirrored = False, mirror == "m1"
    for j, x in enumerate(seats):
        x.reset(env, j, None)
    n = short_normal(scene)
    s0 = np.asarray(scene.start_center, float)
    d = np.asarray(scene.goal, float) - s0
    d /= np.linalg.norm(d)
    foot = (np.asarray(scene.obstacles[0].center, float) - s0) @ d
    path, cmds, contact, before = [], [[], []], None, True
    while True:
        o = policy_obs(env, obs, None)
        yaw = env.bar_yaw()
        act = np.stack([x.act(env, o) for x in seats]).astype(np.float32)
        bar = np.asarray(env.raw_state()["bar_pos"][:2], float)
        before = before and contact is None and (bar - s0) @ d < foot
        if before:
            for j in range(2):
                cmds[j].append(float(command_world(act[j], yaw, j, p.max_speed) @ n))
        obs, _, term, trunc, info = env.step(act)
        for x in seats:
            x.push(obs, np.clip(act, -1.0, 1.0))
        path.append(np.asarray(info["bar_pos"][:2], float))
        if contact is None and info["bumped"]:
            contact = round(float(info["time"]), 3)
        if term or trunc:
            break
    side = post_side(scene, np.asarray(path))
    return {"outcome": info["outcome"], "success": info["outcome"] == "success",
            "post_side": side, "short_side": scene.meta["short_side"],
            "took_short": side == scene.meta["short_side"], "first_contact_s": contact,
            **{f"cmd_short_s{j}": (round(float(np.mean(cmds[j])), 5) if cmds[j] else None)
               for j in range(2)}}


def play(job) -> list[dict]:
    import torch

    torch.set_num_threads(1)
    name, path, seeds, n, start = job
    seats = [ModelSeat(path, False), ModelSeat(path, False)]
    params = run_params(seats[0].cfg, "spec")
    r = math.inf if params.obstacle_range is None else float(params.obstacle_range)
    pairs = {p[1].meta["twin_of"]: p for p in heldout_pairs(n, params, start)}
    rows = []
    for seed in seeds:
        _, a, b = pairs[seed]
        for sight in SIGHTS:
            env = TidyCarryEnv("T1", dataclasses.replace(params,
                                                         obstacle_range=sight_ranges(sight, r)))
            for mirror in MIRRORS:
                for tw in (a, b):
                    rows.append({"model": name, "seed": seed, "member": tw.meta["member"],
                                 "sight": sight, "mirror": mirror,
                                 **play_trip(seats, env, tw, mirror)})
    return rows


def summarize(rows: list[dict]) -> dict:
    out = {}
    for name in sorted({r["model"] for r in rows}):
        out[name] = {}
        for sight in SIGHTS:
            rs = [r for r in rows if r["model"] == name and r["sight"] == sight]
            units: dict = {}
            for r in rs:
                units.setdefault((r["seed"], r["mirror"]), {})[r["member"]] = r
            full = [u for u in units.values() if len(u) == 2]
            both = [u["A"]["success"] and u["B"]["success"] for u in full]
            short = [u["A"]["success"] and u["B"]["success"] and u["A"]["took_short"]
                     and u["B"]["took_short"] for u in full]
            reached = [u for u in full if all(u[m]["post_side"] in ("left", "right")
                                              for m in "AB")]
            change = [u["A"]["post_side"] != u["B"]["post_side"] for u in reached]
            row = {"trips": len(rs), "units": len(full),
                   "success": _mean([r["success"] for r in rs]),
                   "both_completed": _mean(both), "both_short": _mean(short),
                   "route_change": (sum(change) / len(full)) if full else None,
                   "units_reached": len(reached)}
            if sight in ("s0", "s1"):
                see = 0 if sight == "s0" else 1
                row["seeing_cmd_short"] = _mean([r[f"cmd_short_s{see}"] for r in rs])
                row["blind_cmd_short"] = _mean([r[f"cmd_short_s{1 - see}"] for r in rs])
            out[name][sight] = row
        b = out[name]["both"]
        flags = []
        if b["both_completed"] is not None and b["both_completed"] < 0.5:
            flags.append("both-sighted pairs completed < 50%")
        if b["route_change"] is not None and b["route_change"] < 0.25:
            flags.append("rarely changes route (< 25% of pairs)")
        out[name]["drop_flags"] = flags
    return out


def _mean(xs):
    xs = [float(x) for x in xs if x is not None]
    return round(sum(xs) / len(xs), 4) if xs else None


def main(argv: list[str] | None = None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("out")
    ap.add_argument("models", nargs="+", help="NAME=MODEL.zip")
    ap.add_argument("--n", type=int, default=64, help="held-out twin pairs")
    ap.add_argument("--start", type=int, default=0, help="first held-out index (k > START)")
    ap.add_argument("--jobs", type=int, default=1)
    a = ap.parse_args(argv)
    models = [m.split("=", 1) for m in a.models]
    if any(len(m) != 2 for m in models):
        raise SystemExit("models are NAME=MODEL.zip")
    seeds = [p[1].meta["twin_of"] for p in heldout_pairs(a.n, run_params({}, "spec"), a.start)]
    chunks = max(1, a.jobs)
    jobs = [(name, path, seeds[i::chunks], a.n, a.start) for name, path in models
            for i in range(chunks)]
    jobs = [j for j in jobs if j[2]]
    if a.jobs > 1:
        with mp.get_context("fork").Pool(a.jobs) as pool:
            rows = [r for part in pool.map(play, jobs) for r in part]
    else:
        rows = [r for j in jobs for r in play(j)]
    summary = summarize(rows)
    doc = {"meta": {"n": a.n, "start": a.start, "seeds": seeds, "models": dict(models),
                    "sights": SIGHTS, "mirrors": MIRRORS, "rules": "spec"},
           "summary": summary, "trips": rows}
    Path(a.out).write_text(json.dumps(doc, indent=1))
    print(json.dumps(summary, indent=1))
    return doc


if __name__ == "__main__":
    main()
