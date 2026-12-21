"""Branch probe at the goal (astra's C1 probe, the gate of who-leads PROPOSAL B4), evaluation only.

Question: is a brake missing? A frozen robot (--model: the LG_A control's 48M checkpoint ranked
second from the bottom by late-3 learned rate, ties by seed id, chosen before the run) carries with
its training partners (--pool, one root each). An arrival is the first decision after which the bar
centre is within --arrive (0.5 m) of the goal; trips that end before or at it are skipped. For each
root, --per-root (64) arrivals are kept from a fixed list of training scenes (trip j: robot seat
j % 2, partner mirrored j // 2 % 2): the first per-root / 4 of each (seat, mirror) cell, each cell
split by order into a fit half and a test half (32 + 32 per root: 256 arrivals for 4 roots).

From the state at each arrival (a deep copy of the env and both Reader memories) the trip is
continued once per branch: the offset b (each coordinate in {-o, 0, +o}, o = --offset 0.12; all 27
with --branches full, the 6 single-coordinate ones + 0 with --branches axes) is added to the
robot's normalised action (then clipped to [-1, 1]) for --hold (5) decisions; the partner reacts
normally; the trip runs to its normal end. The zero branch must reproduce the original trip
exactly (outcome, end time, final bar position): replay_exact counts the arrivals where it did; a
probe with any mismatch is invalid.

Fit: approach speed (bar xy speed at the arrival) is binned by --speed-bins: "qN" (default q4) =
N bins at the quantiles of the fit half's speeds, or explicit m/s edges "0.2,0.3"; per bin,
the branch with the highest fit-half success is chosen (the zero branch unless another is strictly
better; ties to the smaller offset). Test half: common gain = mean over its arrivals of success
with its bin's branch minus success with zero; per root the same. Oracle gain = mean over test
arrivals of (best branch's success - zero's).

Read (proposal B4): common gain >= 10 points and no root below -5 points -> "brake_missing" (run
B4; a supervised brake may follow); else oracle gain >= 10 points (decided here: the same 10
points) -> "oracle_only" (B4 still runs, no distillation); else "no_gain" (drop B4).

    python scripts/tidycarry/pf_branch_probe.py OUT.json --model lga=PATH \\
        --pool stack2=PATH,s11=PATH,s12=PATH,s13=PATH --workers 15
"""

from __future__ import annotations

import argparse
import copy
import itertools
import json
import multiprocessing as mp
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "src"))

from cross_eval import ModelSeat, policy_obs  # noqa: E402
from scenes import make_scene, run_params, task_of  # noqa: E402

from who_leads.envs.tidycarry.env import TidyCarryEnv  # noqa: E402
from who_leads.envs.tidycarry.scene import TEST_SEED_BASE  # noqa: E402

COMMON_MIN, ROOT_MIN, ORACLE_MIN = 0.10, -0.05, 0.10
_W: dict = {}  # per worker: the loaded seats and the env


def branches(kind: str, o: float) -> list[tuple[float, float, float]]:
    """Zero first. full: all of {-o, 0, o}^3; axes: zero and +-o on one coordinate."""
    if kind == "full":
        out = [b for b in itertools.product((-o, 0.0, o), repeat=3) if any(b)]
    elif kind == "axes":
        out = [tuple(s * o if k == j else 0.0 for k in range(3)) for j in range(3)
               for s in (-1.0, 1.0)]
    else:
        raise SystemExit(f"--branches must be full or axes, got {kind!r}")
    return [(0.0, 0.0, 0.0), *sorted(out, key=lambda b: (sum(x != 0 for x in b), b))]


def candidates(n_root: int, per_root: int, seed: int) -> list[list[int]]:
    """Per root a fixed list of training scene seeds (more than needed: some trips never arrive)."""
    rng = np.random.default_rng([seed, 41])
    return [[int(x) for x in rng.integers(0, TEST_SEED_BASE, 6 * per_root)] for _ in range(n_root)]


def _init(model, pool, rules, kind):
    import torch

    torch.set_num_threads(1)
    robot = ModelSeat(model, mirrored=False)
    partners = [ModelSeat(p, mirrored=False) for _, p in pool]
    params = run_params(robot.cfg, rules)
    _W.update(robot=robot, partners=partners, params=params, kind=kind,
              env=TidyCarryEnv(task_of(kind), params))


def _seats(root: int, j: int):
    robot, partner = _W["robot"], _W["partners"][root]
    partner.mirrored = bool(j // 2 % 2)
    rseat = j % 2
    seats = [robot, partner] if rseat == 0 else [partner, robot]
    return seats, rseat


def _decide(env, seats, obs, rseat, offset=None):
    o = policy_obs(env, obs, None)
    act = np.stack([x.act(env, o) for x in seats]).astype(np.float32)
    if offset is not None:
        act[rseat] = np.clip(act[rseat] + np.asarray(offset, np.float32), -1.0, 1.0)
    obs, _, term, trunc, info = env.step(act)
    for x in seats:
        x.push(obs, np.clip(act, -1.0, 1.0))
    return obs, term or trunc, info


def _arrive(root: int, j: int, s: int, arrive: float):
    """Play trip (root, j) on scene seed s up to its arrival. (env, obs, seats, rseat, k, info)
    at the arrival, or None if the trip ends before or at it."""
    env, params = _W["env"], _W["params"]
    seats, rseat = _seats(root, j)
    obs, info = env.reset(scene=make_scene(_W["kind"], s, params))
    for i, x in enumerate(seats):
        x.reset(env, i, None)
    k = 0
    while True:
        obs, done, info = _decide(env, seats, obs, rseat)
        k += 1
        if done:
            return None
        if info["goal_distance"] <= arrive:
            return env, obs, seats, rseat, k, info


def find_arrival(job) -> dict:
    root, j, s, arrive = job
    got = _arrive(root, j, s, arrive)
    return {"root": root, "j": j, "scene_seed": s, "arrived": got is not None}


def _finish(env, obs, seats, rseat, offset, hold) -> dict:
    n = 0
    while True:
        obs, done, info = _decide(env, seats, obs, rseat, offset if n < hold else None)
        n += 1
        if done:
            return {"outcome": info["outcome"], "time": round(float(info["time"]), 6),
                    "state": hash(env.data.qpos.tobytes() + env.data.qvel.tobytes()),
                    "bar": [float(x) for x in info["bar_pos"][:2]]}


def run_branches(job) -> dict:
    root, j, s, arrive, offs, hold = job
    env, obs, seats, rseat, k, info = _arrive(root, j, s, arrive)
    speed = float(np.hypot(*info["bar_lin_vel"][:2]))
    keep_env = copy.deepcopy(env)
    keep_mem = [copy.deepcopy(x.reader) for x in seats]
    keep_obs = obs.copy()
    original = _finish(env, obs, seats, rseat, None, hold)  # the trip as it was
    out = []
    for b in offs:
        e = copy.deepcopy(keep_env)
        for x, m in zip(seats, keep_mem, strict=True):
            x.reader = copy.deepcopy(m)
        out.append(_finish(e, keep_obs.copy(), seats, rseat, b, hold))
    return {"root": root, "j": j, "scene_seed": s, "robot_seat": rseat,
            "mirrored": bool(j // 2 % 2), "arrival_decision": k,
            "arrival_time": round(float(info["time"]), 6), "speed": round(speed, 4),
            "original": {k: v for k, v in original.items() if k != "state"},
            "replay_exact": out[0] == original,  # full final qpos and qvel included
            "success": [int(x["outcome"] == "success") for x in out],
            "outcomes": [x["outcome"] for x in out]}


def speed_edges(spec: str, fit_speeds: list[float]) -> list[float]:
    """Bin edges: "qN" = the inner N-quantiles of the fit half's speeds, else explicit edges."""
    spec = str(spec).strip()
    if spec.startswith("q"):
        n = int(spec[1:])
        if n < 1:
            raise SystemExit(f"--speed-bins qN needs N >= 1, got {spec!r}")
        qs = np.quantile(fit_speeds, np.arange(1, n) / n) if len(fit_speeds) and n > 1 else []
        return sorted({round(float(x), 6) for x in qs})
    return sorted(float(x) for x in spec.split(",")) if spec else []


def fit_and_test(rows: list[dict], offs: list, spec: str, roots: list[str]) -> dict:
    fit = [r for r in rows if r["split"] == "fit"]
    test = [r for r in rows if r["split"] == "test"]
    edges = speed_edges(spec, [r["speed"] for r in fit])

    def bin_of(v):
        return int(np.searchsorted(edges, v, side="right"))

    n_bins = len(edges) + 1
    choice = []
    for b in range(n_bins):
        rs = [r for r in fit if bin_of(r["speed"]) == b]
        if not rs:
            choice.append(0)
            continue
        mean = np.mean([r["success"] for r in rs], axis=0)
        best = 0
        for i in range(1, len(offs)):  # strictly better only; offs are sorted small first
            if mean[i] > mean[best] + 1e-12:
                best = i
        choice.append(best)
    gains = [r["success"][choice[bin_of(r["speed"])]] - r["success"][0] for r in test]
    oracle = [max(r["success"]) - r["success"][0] for r in test]
    per_root = {}
    for k, name in enumerate(roots):
        g = [x for x, r in zip(gains, test, strict=True) if r["root"] == k]
        per_root[name] = round(float(np.mean(g)), 4) if g else None
    common = float(np.mean(gains)) if gains else 0.0
    orc = float(np.mean(oracle)) if oracle else 0.0
    worst = min((v for v in per_root.values() if v is not None), default=0.0)
    if common >= COMMON_MIN - 1e-9 and worst >= ROOT_MIN - 1e-9:
        read = "brake_missing"
    elif orc >= ORACLE_MIN - 1e-9:
        read = "oracle_only"
    else:
        read = "no_gain"
    bins = []
    for b in range(n_bins):
        lo = edges[b - 1] if b else 0.0
        hi = edges[b] if b < len(edges) else None
        bins.append({"speed": [lo, hi], "branch": list(offs[choice[b]]),
                     "fit_n": sum(bin_of(r["speed"]) == b for r in fit),
                     "test_n": sum(bin_of(r["speed"]) == b for r in test)})
    return {"speed_edges": edges, "bins": bins, "common_gain": round(common, 4),
            "per_root_gain": per_root,
            "oracle_gain": round(orc, 4),
            "zero_success_test": round(float(np.mean([r["success"][0] for r in test])), 4)
            if test else None,
            "read": read}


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


def _pool(a, model, pool, fn, jobs):
    init = (model, pool, a.rules, a.kind)
    if a.workers == 1:
        _init(*init)
        return [fn(j) for j in jobs]
    with mp.get_context("spawn").Pool(a.workers, initializer=_init, initargs=init) as p:
        return p.map(fn, jobs, chunksize=1)


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("out")
    ap.add_argument("--model", required=True, help="NAME=PATH: the frozen probe robot")
    ap.add_argument("--pool", required=True, help="NAME=PATH,...: training partners, one per root")
    ap.add_argument("--per-root", type=int, default=64, help="arrivals per root (fit + test)")
    ap.add_argument("--kind", default="T1e", help="training scene kind (default T1e)")
    ap.add_argument("--arrive", type=float, default=0.5, help="m from the goal (default 0.5)")
    ap.add_argument("--offset", type=float, default=0.12)
    ap.add_argument("--hold", type=int, default=5, help="decisions with the offset (default 5)")
    ap.add_argument("--branches", default="full", choices=("full", "axes"))
    ap.add_argument("--speed-bins", default="q4",
                    help="qN: N bins at the fit half's speed quantiles (default q4), or m/s edges")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--rules", default="spec", choices=("spec", "train"))
    ap.add_argument("--workers", type=int, default=1)
    a = ap.parse_args(argv)
    if a.per_root < 8 or a.per_root % 8 or a.workers < 1 or a.hold < 1 or not a.offset > 0:
        raise SystemExit("--per-root must be a multiple of 8 (4 seat/mirror cells, each split "
                         "in half); --workers, --hold >= 1; --offset > 0")
    if a.kind == "goal-approach":
        raise SystemExit("--kind: real arrivals only (not the goal-approach drill)")
    model = parse_named(a.model, "--model")
    if len(model) != 1:
        raise SystemExit("--model takes one NAME=PATH")
    pool = parse_named(a.pool, "--pool")
    speed_edges(a.speed_bins, [])  # refuse a bad spec before any trip
    offs = branches(a.branches, a.offset)
    cands = candidates(len(pool), a.per_root, a.seed)
    found = _pool(a, model[0][1], pool, find_arrival,
                  [(k, j, s, a.arrive) for k in range(len(pool)) for j, s in enumerate(cands[k])])
    chosen, split = [], {}
    q = a.per_root // 4
    for k in range(len(pool)):
        for cell in ((0, 0), (1, 0), (0, 1), (1, 1)):  # (robot seat, partner mirrored)
            got = [f for f in found if f["root"] == k and f["arrived"]
                   and (f["j"] % 2, f["j"] // 2 % 2) == cell][:q]
            if len(got) < q:
                raise SystemExit(f"root {pool[k][0]}, seat/mirror {cell}: only {len(got)} "
                                 f"arrivals in {len(cands[k]) // 4} trips (need {q})")
            for i, f in enumerate(got):
                split[(k, f["j"])] = "fit" if i < q // 2 else "test"
            chosen += got
    chosen.sort(key=lambda f: (f["root"], f["j"]))
    rows = _pool(a, model[0][1], pool, run_branches,
                 [(f["root"], f["j"], f["scene_seed"], a.arrive, offs, a.hold) for f in chosen])
    for r in rows:
        r["split"], r["root_name"] = split[(r["root"], r["j"])], pool[r["root"]][0]
    exact = sum(r["replay_exact"] for r in rows)
    res = fit_and_test(rows, offs, a.speed_bins, [n for n, _ in pool])
    if exact < len(rows):
        res["read"] = "invalid"  # the zero branch did not reproduce every trip
    out = {"meta": {"tool": "pf_branch_probe", "argv": sys.argv if argv is None else argv,
                    "model": model[0], "pool": pool, "kind": a.kind, "per_root": a.per_root,
                    "arrive": a.arrive, "offset": a.offset, "hold": a.hold,
                    "branches": [list(b) for b in offs], "speed_bins": a.speed_bins,
                    "seed": a.seed,
                    "rules": a.rules,
                    "trips_tried": {pool[k][0]: sum(1 for f in found if f["root"] == k)
                                    for k in range(len(pool))},
                    "arrival_rate": {pool[k][0]: round(np.mean(
                        [f["arrived"] for f in found if f["root"] == k]), 4)
                        for k in range(len(pool))}},
           "replay_exact": exact, "arrivals": len(rows), **res, "rows": rows}
    Path(a.out).write_text(json.dumps(out, indent=1))
    print(json.dumps({"read": res["read"], "common_gain": res["common_gain"],
                      "oracle_gain": res["oracle_gain"], "replay_exact": f"{exact}/{len(rows)}"}))
    return out


if __name__ == "__main__":
    main()
