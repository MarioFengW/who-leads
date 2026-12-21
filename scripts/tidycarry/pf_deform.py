"""Preflight of the scripted partner `deform` (who-leads PROPOSAL B5), evaluation only.

Plays matched blocked T1 training scenes (training layout and seeds, the post overlaps the pair's
straight swept path) under three conditions, with the same scene and the same partner draws per
trip index in every condition:

    firm+deform        a scripted firm partner with deform (deform in seat i % 2)
    firm+deform_perm   the same, but deform's sideways bias b is not computed from what it feels:
                       it replays the b trace recorded in another trip of firm+deform (a fixed
                       derangement of the trips; 0 past that trace's end). The pull no longer
                       causes the bend, so the gap to firm+deform measures contingency.
    model+deform       a trained robot (--model, a qualified LG_A robot) with deform, in the
                       other seat, played mirrored on half the trips (i // 2 % 2)

Pass (proposal B5): firm+deform success >= 50%; firm+deform at least 20 points above
firm+deform_perm; model+deform below 30% (still a real challenge). Without --model the third bar
is reported as null and the verdict is "incomplete". Each condition also counts unresolved trips
(the bar never got past the post: describe() post_side "not_reached") and grip losses before
passage (grip lost with the bar not past the post).

    python scripts/tidycarry/pf_deform.py OUT.json --n 256 --model lga=PATH/model_48000000_steps.zip

Writes OUT.json: meta (arguments, scene seeds), per condition the counts and rates, the bars and
the verdict, and with --rows every trip's row (describe() fields, seats, deform's bias summary).
"""

from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "src"))

from analyze_run import describe, phase  # noqa: E402
from cross_eval import ModelSeat, ScriptSeat, policy_obs  # noqa: E402
from scenes import make_scene, run_params  # noqa: E402

from who_leads.envs.tidycarry.env import TidyCarryEnv  # noqa: E402
from who_leads.envs.tidycarry.scene import TEST_SEED_BASE, rect_hits, swept_footprint  # noqa: E402

CONDITIONS = ("firm+deform", "firm+deform_perm", "model+deform")
BARS = {"firm_deform_min": 0.50, "contingency_gap_min": 0.20, "model_deform_max": 0.30}


def post_blocks(scene, params) -> bool:
    """The post (any obstacle) overlaps the pair's straight swept path start -> goal."""
    center, half, yaw = swept_footprint(scene, params)
    return any(rect_hits(center, half, yaw, s) for s in scene.obstacles)


def blocked_scenes(n: int, seed: int, params) -> list[int]:
    """The first n training-layout T1 seeds (drawn from a stream of `seed`) whose post blocks."""
    rng = np.random.default_rng([seed, 5])
    out = []
    while len(out) < n:
        s = int(rng.integers(0, TEST_SEED_BASE))
        if post_blocks(make_scene("T1", s, params), params):
            out.append(s)
    return out


def derangement(n: int, seed: int) -> list[int]:
    """perm[i] != i for every i (n >= 2): a random order, each trip takes its successor's trace."""
    order = np.random.default_rng([seed, 6]).permutation(n)
    perm = [0] * n
    for k in range(n):
        perm[int(order[k])] = int(order[(k + 1) % n])
    return perm


def play_trip(env, seats, scene, rngs) -> tuple[dict, list | None]:
    obs, info = env.reset(scene=scene)
    for j, x in enumerate(seats):
        x.reset(env, j, rngs[j])
    events = []
    while True:
        o = policy_obs(env, obs, None)
        act = np.stack([x.act(env, o) for x in seats]).astype(np.float32)
        obs, _, term, trunc, info = env.step(act)
        for x in seats:
            x.push(obs, np.clip(act, -1.0, 1.0))
        events += info["events"]
        if term or trunc:
            break
    row = describe(env, info, env.frames, events)
    row["phase"] = phase(row)
    trace = None
    for j, x in enumerate(seats):
        if isinstance(x, ScriptSeat):
            row[f"seat{j}"] = x.partner.info
            if x.partner.style == "deform":
                trace = list(x.partner.bias_trace)
                b = np.abs(np.asarray(trace)) if trace else np.zeros(1)
                row["deform_seat"] = j
                row["bias_mean_abs"] = round(float(b.mean()), 4)
                row["bias_max_abs"] = round(float(b.max()), 4)
    return row, trace


def run_jobs(job) -> list[tuple]:
    """job = (condition, [(i, seed, replay or None)], params rules, model spec or None, seed)."""
    import torch

    torch.set_num_threads(1)
    cond, trips, rules, model, seed = job
    model_seat = ModelSeat(model[1], mirrored=False) if model else None
    params = run_params(model_seat.cfg if model_seat else {}, rules)
    env = TidyCarryEnv("T1", params, record=True)
    out = []
    for i, s, replay in trips:
        ds = i % 2  # deform's seat
        deform = ScriptSeat("deform")
        if cond == "model+deform":
            model_seat.mirrored = bool(i // 2 % 2)
            other = model_seat
        else:
            other = ScriptSeat("firm")
        seats = [deform, other] if ds == 0 else [other, deform]
        rngs = [np.random.default_rng([seed, i, j]) for j in range(2)]  # matched per trip index
        if replay is not None:
            deform.partner.reset = _replaying(deform.partner, np.asarray(replay, float))
        row, trace = play_trip(env, seats, make_scene("T1", s, params), rngs)
        row.update(cond=cond, i=i, scene_seed=s,
                   mirrored=bool(i // 2 % 2) if cond == "model+deform" else None)
        out.append((row, trace))
    return out


def _replaying(partner, replay):
    reset = partner.reset

    def go(env, seat, rng):
        reset(env, seat, rng)
        partner.bias_replay = replay

    return go


def summary(rows: list[dict]) -> dict:
    n = len(rows)
    succ = sum(r["outcome"] == "success" for r in rows)
    unresolved = sum(r["post_side"] == "not_reached" for r in rows)
    grip_before = sum(r["scenario"] == "grip_lost" and r["post_side"] == "not_reached"
                      for r in rows)
    out = {"n": n, "success": succ, "success_rate": round(succ / n, 4) if n else None,
           "unresolved": unresolved, "grip_lost_before_pass": grip_before,
           "outcomes": {}, "phases": {}}
    for r in rows:
        out["outcomes"][r["outcome"]] = out["outcomes"].get(r["outcome"], 0) + 1
        k = r["phase"] or "success"
        out["phases"][k] = out["phases"].get(k, 0) + 1
    b = [r["bias_mean_abs"] for r in rows if "bias_mean_abs" in r]
    out["bias_mean_abs"] = round(float(np.mean(b)), 4) if b else None
    return out


def chunks(items: list, k: int) -> list[list]:
    k = max(1, min(k, len(items)))
    return [items[j::k] for j in range(k)]


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("out", help="output JSON")
    ap.add_argument("--n", type=int, default=256, help="blocked T1 training scenes (default 256)")
    ap.add_argument("--seed", type=int, default=0, help="scene and partner streams")
    ap.add_argument("--model", help="NAME=PATH: a qualified LG_A robot (model.zip or "
                                    "model_*_steps.zip next to its vecnormalize)")
    ap.add_argument("--rules", default="spec", choices=("spec", "train"),
                    help="spec: the spec v3 robot; train: the model's own training rules")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--rows", action="store_true", help="also write every trip's row")
    a = ap.parse_args(argv)
    if a.n < 2:
        raise SystemExit("--n must be >= 2 (the permuted condition needs two trips)")
    if a.workers < 1:
        raise SystemExit("--workers must be >= 1")
    model = None
    if a.model:
        name, eq, path = a.model.partition("=")
        if not eq or not name or not path:
            raise SystemExit(f"--model must be NAME=PATH, got {a.model!r}")
        if not Path(path).is_file():
            raise SystemExit(f"--model: no such file {path}")
        model = (name, path)
    if a.rules == "train" and not model:
        raise SystemExit("--rules train needs --model (the rules are the model's)")
    params = run_params(ModelSeat(model[1], False).cfg if model else {}, a.rules)
    seeds = blocked_scenes(a.n, a.seed, params)
    trips = [(i, s, None) for i, s in enumerate(seeds)]

    def run(cond, items):
        jobs = [(cond, c, a.rules, model, a.seed) for c in chunks(items, a.workers)]
        if a.workers == 1:
            res = [run_jobs(j) for j in jobs]
        else:
            with mp.get_context("spawn").Pool(a.workers) as pool:
                res = pool.map(run_jobs, jobs)
        return sorted((x for r in res for x in r), key=lambda x: x[0]["i"])

    base = run("firm+deform", trips)
    perm = derangement(a.n, a.seed)
    traces = [t for _, t in base]
    perm_rows = run("firm+deform_perm", [(i, s, traces[perm[i]]) for i, s, _ in trips])
    for (row, _), i in zip(perm_rows, range(a.n), strict=True):
        row["replayed_from"] = perm[i]
    rows = {"firm+deform": [r for r, _ in base], "firm+deform_perm": [r for r, _ in perm_rows]}
    if model:
        rows["model+deform"] = [r for r, _ in run("model+deform", trips)]
    res = {c: summary(rs) for c, rs in rows.items()}
    sa = res["firm+deform"]["success_rate"]
    sp = res["firm+deform_perm"]["success_rate"]
    sm = res["model+deform"]["success_rate"] if model else None
    bars = {"firm_deform": {"value": sa, "min": BARS["firm_deform_min"],
                            "pass": sa >= BARS["firm_deform_min"]},
            "contingency_gap": {"value": round(sa - sp, 4), "min": BARS["contingency_gap_min"],
                                "pass": sa - sp >= BARS["contingency_gap_min"] - 1e-9},
            "model_deform": {"value": sm, "max": BARS["model_deform_max"],
                             "pass": None if sm is None else sm < BARS["model_deform_max"]}}
    passes = [b["pass"] for b in bars.values()]
    verdict = ("fail" if False in passes else "incomplete" if None in passes else "pass")
    out = {"meta": {"tool": "pf_deform", "argv": sys.argv if argv is None else argv,
                    "n": a.n, "seed": a.seed, "rules": a.rules,
                    "model": model[1] if model else None, "scene_seeds": seeds,
                    "derangement": perm},
           "conditions": res, "bars": bars, "verdict": verdict}
    if a.rows:
        out["rows"] = rows
    Path(a.out).write_text(json.dumps(out, indent=1, default=_json))
    print(json.dumps({"verdict": verdict, **{c: (r["success_rate"], r["unresolved"],
                                                 r["grip_lost_before_pass"])
                                             for c, r in res.items()}}))
    return out


def _json(x):
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating,)):
        f = float(x)
        return None if math.isnan(f) else f
    if isinstance(x, np.ndarray):
        return x.tolist()
    raise TypeError(type(x))


if __name__ == "__main__":
    main()
