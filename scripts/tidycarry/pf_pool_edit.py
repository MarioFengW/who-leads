"""Preflight of the edited pool partners (who-leads PROPOSAL B1), evaluation only.

N training-layout T1 scenes (default 256, training seeds) x the pool partners (--pool), balanced
over partner, mirror and seat (trip i: partner i % P, mirrored (i // P) % 2, learner seat
(i // 2P) % 2), a frozen qualified LG_A robot (--learner) in the other seat. Every trip is played
three times with the same scene and the same draws:

    clean   the partner sees the world as it is
    goal    the partner sees its goal moved (pool_edit: --pool-goal-shift's edit, on every trip)
    post    on blocked scenes, the partner sees the first blocker moved toward the side it would
            pass alone and grown (--pool-post-shift's edit, every blocked trip); unblocked scenes
            are not edited and not played again (they equal clean)

so 3 x N trips at most (768 for N = 256). Bars (set in the proposal before any run):

    goal shift passes if, over all N trips, settle failures (analyze_run.phase "settle": the bar
        entered the goal circle, no success) rise by at least 5 points, entry into the goal
        circle falls by at most 5 points, and success keeps at least 60% of clean success.
    post shift passes if the side the bar passes the post (describe() post_side) flips in at least
        30% of the edited blocked trips (a trip unresolved in either play, "not_reached", counts
        as no flip and is reported) and success on those trips keeps at least 60% of their clean
        success (decided here: the success bar on the blocked trips, the only ones edited).

    python scripts/tidycarry/pf_pool_edit.py OUT.json --learner lga=PATH \\
        --pool stack2=PATH,s11=PATH,s12=PATH,s13=PATH --n 256 --workers 15

Writes OUT.json: meta, per condition counts and rates, the bars and verdicts per edit, and with
--rows every trip's row.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import sys
from argparse import Namespace
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "src"))

from analyze_run import describe, phase  # noqa: E402
from cross_eval import ModelSeat, policy_obs  # noqa: E402
from pool_edit import PoolEdit, first_blocker, parse_range  # noqa: E402
from scenes import make_scene, run_params  # noqa: E402

from who_leads.envs.tidycarry.env import TidyCarryEnv  # noqa: E402
from who_leads.envs.tidycarry.scene import TEST_SEED_BASE  # noqa: E402

BARS = {"settle_rise_min": 0.05, "entry_drop_max": 0.05, "keep_success_min": 0.60,
        "flip_min": 0.30}


def scene_seeds(n: int, seed: int) -> list[int]:
    rng = np.random.default_rng([seed, 11])
    return [int(x) for x in rng.integers(0, TEST_SEED_BASE, n)]


def balance(i: int, n_pool: int) -> tuple[int, bool, int]:
    """(partner index, mirrored, learner seat) of trip i."""
    return i % n_pool, bool(i // n_pool % 2), i // (2 * n_pool) % 2


def play(env, learner, partner, lseat, scene, edit) -> dict:
    obs, _ = env.reset(scene=scene)
    pseat = 1 - lseat
    seats = [None, None]
    seats[lseat], seats[pseat] = learner, partner
    for j, x in enumerate(seats):
        x.reset(env, j, None)
    events = []
    while True:
        o = policy_obs(env, obs, None)
        po = o if edit is None else edit.edit(o, pseat)
        act = np.stack([learner.act(env, o) if j == lseat else partner.act(env, po)
                        for j in range(2)]).astype(np.float32)
        obs, _, term, trunc, info = env.step(act)
        for x in seats:
            x.push(obs, np.clip(act, -1.0, 1.0))
        events += info["events"]
        if term or trunc:
            break
    row = describe(env, info, env.frames, events)
    row["phase"] = phase(row)
    return row


def run_chunk(job) -> list[dict]:
    import torch

    torch.set_num_threads(1)
    trips, learner_path, pool, rules, ranges, seed = job
    learner = ModelSeat(learner_path, mirrored=False)
    partners = [ModelSeat(p, mirrored=False) for _, p in pool]
    params = run_params(learner.cfg, rules)
    env = TidyCarryEnv("T1", params, record=True)
    out = []
    for i, s in trips:
        k, mirrored, lseat = balance(i, len(pool))
        partner = partners[k]
        partner.mirrored = mirrored
        scene = make_scene("T1", s, params)
        blocked = first_blocker(scene, params) is not None
        for cond in ("clean", "goal", "post"):
            edit = None
            if cond != "clean":
                if cond == "post" and not blocked:
                    continue
                a = Namespace(seed=seed, pool_goal_shift=ranges["goal"] if cond == "goal" else "",
                              pool_post_shift=ranges["post"] if cond == "post" else "")
                edit = PoolEdit(a, i, params)  # stream (seed, i): the same draws per trip
                edit.draw(scene, force=True)
            row = play(env, learner, partner, lseat, scene, edit)
            row.update(cond=cond, i=i, scene_seed=s, partner=pool[k][0], mirrored=mirrored,
                       learner_seat=lseat, blocked=blocked)
            if edit is not None:
                row.update(edit.record())
            out.append(row)
    return out


def rates(rows: list[dict]) -> dict:
    n = len(rows)

    def r(x):
        return round(x / n, 4) if n else None

    succ = sum(x["outcome"] == "success" for x in rows)
    entry = sum(x["entered_goal"] for x in rows)
    settle = sum(x["phase"] == "settle" for x in rows)
    return {"n": n, "success": succ, "success_rate": r(succ), "entry": entry,
            "entry_rate": r(entry),
            "settle_fail": settle, "settle_fail_rate": r(settle),
            "launch_fail": sum(x["phase"] == "launch" for x in rows),
            "pass_fail": sum(x["phase"] == "pass" for x in rows),
            "unresolved": sum(x["post_side"] == "not_reached" for x in rows if x["blocked"])}


def verdicts(rows: list[dict]) -> dict:
    by = {c: {x["i"]: x for x in rows if x["cond"] == c} for c in ("clean", "goal", "post")}
    clean, goal = list(by["clean"].values()), list(by["goal"].values())
    rc, rg = rates(clean), rates(goal)
    g = {"settle_rise": {"value": round(rg["settle_fail_rate"] - rc["settle_fail_rate"], 4),
                         "min": BARS["settle_rise_min"]},
         "entry_drop": {"value": round(rc["entry_rate"] - rg["entry_rate"], 4),
                        "max": BARS["entry_drop_max"]},
         "keep_success": {"value": (round(rg["success_rate"] / rc["success_rate"], 4)
                                    if rc["success_rate"] else None),
                          "min": BARS["keep_success_min"]}}
    g["settle_rise"]["pass"] = g["settle_rise"]["value"] >= BARS["settle_rise_min"] - 1e-9
    g["entry_drop"]["pass"] = g["entry_drop"]["value"] <= BARS["entry_drop_max"] + 1e-9
    ks = g["keep_success"]["value"]
    g["keep_success"]["pass"] = None if ks is None else ks >= BARS["keep_success_min"] - 1e-9
    edited = sorted(by["post"])
    pc = [by["clean"][i] for i in edited]
    pp = [by["post"][i] for i in edited]
    flips = sum(a["post_side"] in ("left", "right") and b["post_side"] in ("left", "right")
                and a["post_side"] != b["post_side"] for a, b in zip(pc, pp, strict=True))
    unres = sum("not_reached" in (a["post_side"], b["post_side"]) for a, b in zip(pc, pp,
                                                                                  strict=True))
    rpc, rpp = rates(pc), rates(pp)
    n = len(edited)
    p = {"flip": {"value": round(flips / n, 4) if n else None, "min": BARS["flip_min"],
                  "flips": flips, "edited_blocked": n, "unresolved_either": unres,
                  "flip_of_resolved": round(flips / (n - unres), 4) if n > unres else None,
                  "post_seen": sum(bool(b.get("post_seen")) for b in pp)},
         "keep_success": {"value": (round(rpp["success_rate"] / rpc["success_rate"], 4)
                                    if n and rpc["success_rate"] else None),
                          "min": BARS["keep_success_min"]}}
    p["flip"]["pass"] = None if not n else p["flip"]["value"] >= BARS["flip_min"] - 1e-9
    ks = p["keep_success"]["value"]
    p["keep_success"]["pass"] = None if ks is None else ks >= BARS["keep_success_min"] - 1e-9

    def verdict(bars):
        v = [b["pass"] for b in bars.values()]
        return "fail" if False in v else "incomplete" if None in v else "pass"

    return {"conditions": {"clean": rc, "goal": rg, "clean_blocked": rpc, "post": rpp},
            "goal_shift": {"bars": g, "verdict": verdict(g)},
            "post_shift": {"bars": p, "verdict": verdict(p)}}


def parse_named(spec: str, flag: str) -> list[tuple[str, str]]:
    out = []
    for part in spec.split(","):
        name, eq, path = part.partition("=")
        if not eq or not name or not path:
            raise SystemExit(f"{flag}: NAME=PATH expected, got {part!r}")
        if not Path(path).is_file():
            raise SystemExit(f"{flag}: no such file {path}")
        out.append((name, path))
    return out


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("out", help="output JSON")
    ap.add_argument("--learner", required=True, help="NAME=PATH: a frozen qualified LG_A robot")
    ap.add_argument("--pool", required=True, help="NAME=PATH,...: the pool partners")
    ap.add_argument("--n", type=int, default=256, help="T1 training scenes (default 256)")
    ap.add_argument("--goal-shift", default="0.10,0.30", help="LO,HI m (default 0.10,0.30)")
    ap.add_argument("--post-shift", default="0.2,0.4", help="LO,HI m (default 0.2,0.4)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--rules", default="spec", choices=("spec", "train"))
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--rows", action="store_true")
    a = ap.parse_args(argv)
    if a.n < 1 or a.workers < 1:
        raise SystemExit("--n and --workers must be >= 1")
    learner = parse_named(a.learner, "--learner")
    if len(learner) != 1:
        raise SystemExit("--learner takes one NAME=PATH")
    pool = parse_named(a.pool, "--pool")
    ranges = {"goal": a.goal_shift, "post": a.post_shift}
    parse_range(a.goal_shift, "--goal-shift")
    parse_range(a.post_shift, "--post-shift")
    if a.n % (2 * len(pool) * 2):
        print(f"note: --n {a.n} is not a multiple of {4 * len(pool)}: balance is not exact",
              file=sys.stderr)
    seeds = scene_seeds(a.n, a.seed)
    trips = list(enumerate(seeds))
    k = max(1, min(a.workers, len(trips)))
    jobs = [(trips[j::k], learner[0][1], pool, a.rules, ranges, a.seed) for j in range(k)]
    if k == 1:
        res = [run_chunk(jobs[0])]
    else:
        with mp.get_context("spawn").Pool(k) as p:
            res = p.map(run_chunk, jobs)
    rows = sorted((x for r in res for x in r), key=lambda x: (x["i"], x["cond"]))
    v = verdicts(rows)
    out = {"meta": {"tool": "pf_pool_edit", "argv": sys.argv if argv is None else argv,
                    "n": a.n, "seed": a.seed, "rules": a.rules, "learner": learner[0],
                    "pool": pool, "goal_shift": a.goal_shift, "post_shift": a.post_shift,
                    "trips": len(rows), "scene_seeds": seeds}, **v}
    if a.rows:
        out["rows"] = rows
    Path(a.out).write_text(json.dumps(out, indent=1))
    print(json.dumps({"goal_shift": v["goal_shift"]["verdict"],
                      "post_shift": v["post_shift"]["verdict"], "trips": len(rows),
                      **{c: r["success_rate"] for c, r in v["conditions"].items()}}))
    return out


if __name__ == "__main__":
    main()
