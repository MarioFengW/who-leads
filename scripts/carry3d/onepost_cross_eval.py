"""Eval-only One-Post cross-play ("strangers"): robots trained in SEPARATE runs share one Bar, first meeting.

Question: does a robot that passes the post on one side (its own habit) still carry the Bar with a robot
from another run whose habit is the other side? Self-play (robot with itself) gives each robot's habit and
its own success; cross-play puts robot A on Bar end 0 and robot B on Bar end 1, then swaps the ends
(both end orders, lesson 0012).

Inputs per robot: each end normalizes its own observation with its OWN VecNormalize statistics and gets
the frame history / time-left input it was trained with (sb3_stranger_eval.load / Seat, as onepost_eval).
Mixed --post-goal-frame (pgf) pairs: the env is built WITHOUT the extra input (its obstacle slot 3 is then
all zeros, as in every frame of a model trained without it), and an end trained with pgf writes
onepost.post_goal_frame_slot(frame) into slot 3 of each newest frame itself. post_goal_frame_slot is a pure
function of the frame's own numbers, which is exactly what PairEnv._add_features writes in training, so
each end sees the input it was trained with. --lookahead models are refused (that input needs env state).

Scenes: onepost.eval_scenes(2 * max(n_blocked, n_clear), key=--eval-key); the first --n-blocked BLOCKED
and --n-clear CLEAR scenes. Reset seed = eval_key * 1000 + seed_k (BLOCKED j -> 2j, CLEAR j -> 2j + 1), as
onepost_eval. Info mode "both" (every model here was trained with --both-informed-frac 1.0). Clock:
onepost.MAX_DECISIONS. Deterministic actions.

Per episode (one JSON line): outcome, success (held inside 25 cm for 2 s), ok25, ok8; side = Bar-centre
passing side (onepost.passing_side, any episode), passage_side (clean episodes only); side_end0/side_end1 =
passing side of each robot's own body path; straddle = the two robots went round opposite sides; split =
BLOCKED episode that failed (collision/detach/drop) before the Bar centre reached the post along the
start->goal line ("crash before passing"); opposed_frac as onepost_line_pairs (lateral pushes of opposite
sign in the 1.5 m approach window); the Bar-centre path every 5 decisions.

Single process, resumable: rows are appended to OUT_DIR/rows.jsonl per (end0, end1) block and blocks
already there are skipped; OUT_DIR/summary.json is rewritten at the end.

usage: onepost_cross_eval.py OUT_DIR NAME=SPEC [NAME=SPEC ...] [--eval-key K] [--n-blocked 64] [--n-clear 32]
       [--pairs self cross] [--only NAME,NAME ...]
SPEC = RUN_DIR (model.zip + vecnormalize.pkl) or RUN_DIR:STEPS.
"""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

_HERE = str(Path(__file__).resolve().parent)
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)
from sb3_pair import FAILURES, PairEnv  # noqa: E402
from sb3_stranger_eval import Seat, enable_fast_act, load, time_left  # noqa: E402

from cocarry import onepost as op  # noqa: E402
from cocarry.env import FRAME_SIZE  # noqa: E402

APPROACH_M = 1.5  # approach window: Bar centre within this far behind the post, along the line
PUSH_MIN = 0.1  # a lateral push counts only above this (normalized action units)
MODE = "both"


def own_row(agent, row) -> np.ndarray:
    """The env row (built without pgf / lookahead) as this end's model expects it: with pgf, slot 3 of the
    newest frame filled from that frame's own numbers (what PairEnv._add_features writes in training)."""
    row = np.array(row, np.float32, copy=True)
    if getattr(agent, "lookahead", False):
        raise ValueError("--lookahead models are not supported (the input needs env state)")
    extra = row.size % FRAME_SIZE
    frames = row[:row.size - extra].reshape(-1, FRAME_SIZE)
    if np.any(frames[:, op.GOAL_FRAME_SLOT] != 0.0):
        raise ValueError("env row already carries slot-3 numbers: build PairEnv without post_goal_frame")
    if getattr(agent, "post_goal_frame", False):
        frames[-1, op.GOAL_FRAME_SLOT] = op.post_goal_frame_slot(frames[-1])
        row[:row.size - extra] = frames.ravel()
    return row


class CrossSeat(Seat):
    """A Seat that first adapts the shared env row to this end's own input features (own_row)."""

    def act(self, row, left):
        return super().act(own_row(self.agent, row), left)


def scene_list(eval_key: int, n_blocked: int, n_clear: int):
    """[(seed_k, scene)]: the first n_blocked BLOCKED then n_clear CLEAR eval scenes of eval_key."""
    half = max(n_blocked, n_clear)
    scenes = op.eval_scenes(2 * half, key=eval_key)
    blocked, clear = scenes[:half], scenes[half:]
    return ([(2 * j, sc) for j, sc in enumerate(blocked[:n_blocked])]
            + [(2 * j + 1, sc) for j, sc in enumerate(clear[:n_clear])])


def run_episode(agents, names, sc, eval_key: int, seed_k: int) -> dict:
    """One episode: Bar end 0 acts from agents[0], end 1 from agents[1]."""
    holds = {getattr(a, "action_hold", 1) for a in agents}
    if len(holds) != 1:
        raise ValueError(f"the two ends were trained with different --action-hold values {holds}")
    env = PairEnv(eval_key * 1000 + seed_k, 4.8, 0.25, 1.0, info_mode=MODE, task="onepost",
                  start_goal=sc.as_tuple(), action_hold=holds.pop())
    movers = [[], []]
    inner = env.lane.env.step  # PairEnv's recording step; add the two robots' body positions

    def mover_recording_step(actions):
        result = inner(actions)
        for e in range(2):
            movers[e].append([float(v) for v in result[2].mover_poses[e, :2]])
        return result

    env.lane.env.step = mover_recording_step
    obs, _ = env.reset()
    seats = [CrossSeat(a) for a in agents]
    s, g = np.asarray(sc.start, float), np.asarray(sc.goal, float)
    u = (g - s) / np.linalg.norm(g - s)
    normal = np.array([-u[1], u[0]])
    post_along = float((np.asarray(sc.post) - s) @ u)
    path, steps, approach, opposed = [list(sc.start)], 0, 0, 0
    while True:
        left = time_left(env)
        action = np.stack([seat.act(obs[end], left) for end, seat in enumerate(seats)])
        bar_along = float((np.asarray(path[-1]) - s) @ u)
        if post_along - APPROACH_M <= bar_along < post_along:
            yaw = env.lane.env.env._bar_yaw()
            rot = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
            push = (np.clip(action[:, :2], -1, 1) @ rot.T) @ normal
            approach += 1
            opposed += int(min(abs(push[0]), abs(push[1])) > PUSH_MIN and push[0] * push[1] < 0)
        obs, _, term, trunc, info = env.step(action)
        steps += 1
        path.append([float(v) for v in env.last_bar_xy])
        if term or trunc:
            break
    outcome = info["outcome"]
    bar = np.asarray(path)
    d = float(np.linalg.norm(bar[-1] - g))
    clean = outcome not in FAILURES
    side = op.passing_side(sc, bar)
    sides = [op.passing_side(sc, np.asarray(m)) if m else None for m in movers]
    return {"end0": names[0], "end1": names[1], "self": names[0] == names[1], "seed_k": seed_k,
            "label": sc.label, "trip": round(sc.trip, 4), "radius": round(sc.radius, 4),
            "start": list(sc.start), "goal": list(sc.goal), "post": list(sc.post),
            "outcome": outcome, "success": int(outcome == "success"),
            "ok25": int(clean and d <= 0.25), "ok8": int(clean and d <= 0.08),
            "end_dist_m": round(d, 4), "decisions": steps,
            "side": side, "passage_side": side if clean and sc.label == "BLOCKED" else None,
            "side_end0": sides[0], "side_end1": sides[1],
            "straddle": int(None not in sides and sides[0] != sides[1]),
            "split": int(sc.label == "BLOCKED" and not clean and side is None),
            "opposed_frac": round(opposed / approach, 4) if approach else None,
            "path": [[round(x, 3), round(y, 3)] for x, y in path[::5] + [path[-1]]]}


def blocks(names, kinds, only=None):
    """(end0, end1) blocks: self pairs, then every ordered cross pair (both end orders)."""
    out = []
    if "self" in kinds:
        out += [(a, a) for a in names]
    if "cross" in kinds:
        for i, x in enumerate(names):
            for y in names[i + 1:]:
                out += [(x, y), (y, x)]
    if only:
        keep = [set(o.split(",")) for o in only]
        out = [p for p in out if set(p) in keep]
    return out


def summarize(rows) -> dict:
    t = defaultdict(lambda: defaultdict(int))
    for r in rows:
        for key in (f"{r['end0']}|{r['end1']} {r['label']}",):
            x = t[key]
            x["n"] += 1
            for f in ("success", "ok25", "ok8", "straddle", "split"):
                x[f] += r[f]
            x[r["outcome"]] += 0 if r["outcome"] == "success" else 1
            for f in ("side", "passage_side", "side_end0", "side_end1"):
                if r[f]:
                    x[f"{f}_{r[f]}"] += 1
    return {k: dict(v) for k, v in sorted(t.items())}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("out", type=Path, help="output folder (rows.jsonl, summary.json)")
    p.add_argument("robots", nargs="+", help="NAME=SPEC")
    p.add_argument("--eval-key", type=int, required=True)
    p.add_argument("--n-blocked", type=int, default=64)
    p.add_argument("--n-clear", type=int, default=32)
    p.add_argument("--pairs", nargs="+", choices=["self", "cross"], default=["self", "cross"])
    p.add_argument("--only", nargs="+", help="only these unordered pairs, e.g. A,B A,A")
    a = p.parse_args(argv)
    if a.eval_key == op.ONEPOST_EVAL_KEY:
        p.error("pick a fresh --eval-key (not the default dev key)")
    specs = dict(r.split("=", 1) for r in a.robots)
    agents = {name: load(spec) for name, spec in specs.items()}
    for ag in agents.values():
        enable_fast_act(ag)  # same actions, less per-decision overhead
    for name, ag in agents.items():
        if ag.lookahead:
            p.error(f"{name}: --lookahead models are not supported")
        if getattr(ag, "task", None) not in (None, "onepost"):  # None = legacy model (saved before tasks were recorded)
            p.error(f"{name}: trained on --task {ag.task}; this tool runs One-Post scenes only")
        if getattr(ag, "waypoint", False):
            p.error(f"{name}: reads the private waypoint input; not supported here (use onepost_eval.py "
                    "--waypoint-cases)")
    scenes = scene_list(a.eval_key, a.n_blocked, a.n_clear)
    a.out.mkdir(parents=True, exist_ok=True)
    rows_path = a.out / "rows.jsonl"
    done = defaultdict(set)
    if rows_path.exists():
        for line in rows_path.read_text().splitlines():
            r = json.loads(line)
            done[(r["end0"], r["end1"])].add(r["seed_k"])
    (a.out / "config.json").write_text(json.dumps({
        "robots": specs, "eval_key": a.eval_key, "n_blocked": a.n_blocked, "n_clear": a.n_clear,
        "mode": MODE, "clock": op.MAX_DECISIONS, "approach_m": APPROACH_M, "push_min": PUSH_MIN,
        "pgf": {n: bool(ag.post_goal_frame) for n, ag in agents.items()}}, indent=1) + "\n")
    for e0, e1 in blocks(list(specs), a.pairs, a.only):
        todo = [(k, sc) for k, sc in scenes if k not in done[(e0, e1)]]
        if not todo:
            continue
        with rows_path.open("a") as f:
            for seed_k, sc in todo:
                r = run_episode([agents[e0], agents[e1]], (e0, e1), sc, a.eval_key, seed_k)
                f.write(json.dumps(r) + "\n")
                f.flush()
        sub = [json.loads(x) for x in rows_path.read_text().splitlines()]
        for key, x in summarize([r for r in sub if (r["end0"], r["end1"]) == (e0, e1)]).items():
            print(key, f"success {x['success']}/{x['n']} split {x['split']} straddle {x['straddle']} "
                  f"bar L{x.get('side_left', 0)}/R{x.get('side_right', 0)} "
                  f"collision {x.get('collision', 0)} detach {x.get('detach', 0)} timeout {x.get('timeout', 0)}",
                  flush=True)
    rows = [json.loads(x) for x in rows_path.read_text().splitlines()]
    (a.out / "summary.json").write_text(json.dumps(summarize(rows), indent=1) + "\n")


if __name__ == "__main__":
    main()
