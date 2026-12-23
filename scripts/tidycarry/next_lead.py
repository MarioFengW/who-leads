"""next_lead.py OUT.json --model MODEL.zip --kind T4 [--key 8] [--n 64] [--leader-seat 0]
                      [--compliance 0.2]

Does a robot follow a partner that knows the way? (t148-next research tool; evaluation only.)
One seat is the route leader: next_ref.Pilot plans a route for the bar from the obstacles sensed
so far (4 m from either base) and next_teach.teacher_actions turns the planned bar twist into that
seat's own action, giving way to the force it feels by --compliance. The other seat is a trained
robot (cross_eval.make_seat: Reader models and mirror: / script:STYLE specs work too), which is
told nothing about the leader or its route.

--model script:pair: the leader in both seats (one plan), the check that the leader is able.

Per trip: cross_eval's row (outcome, time, post_side = the side the bar centre passed the planted
obstacle, scene.obstacles[0]), and route_side = the side on which the leader's FIRST planned route
passes it (same rule, analyze_run.post_side; None if it does not pass it). A trip where the leader
finds no route at the start is not played: outcome "skipped" (it counts in n, not as a success).
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "src"))

import cross_eval as ce  # noqa: E402
from analyze_run import describe, phase, post_side  # noqa: E402
from next_ref import Pilot  # noqa: E402
from next_teach import teacher_actions  # noqa: E402
from train_ppo import eval_scenes, run_params, task_of  # noqa: E402

from who_leads.envs.tidycarry.env import TidyCarryEnv  # noqa: E402

MARGINS = [0.25, 0.15, 0.10, 0.05]
KNOWN_RANGE = 4.0  # m, the robots' own sensing range
PAIR = "script:pair"


def route_side(scene, poses) -> str | None:
    """post_side of a planned route (its corners, joined by straight moves), None if it does not
    pass the planted obstacle."""
    p = np.asarray(poses, float)[:, :2]
    path = [p[:1]]
    for a, b in zip(p, p[1:], strict=False):
        n = max(1, int(np.ceil(np.hypot(*(b - a)) / 0.02)))
        path.append(a + np.arange(1, n + 1)[:, None] / n * (b - a))
    side = post_side(scene, np.concatenate(path))
    return side if side in ("left", "right") else None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("out")
    ap.add_argument("--model", required=True, help=f"the follower, or {PAIR}")
    ap.add_argument("--kind", default="T4", choices=("T1", "T4", "T8"))
    ap.add_argument("--key", type=int, default=8)
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--leader-seat", type=int, default=0, choices=(0, 1))
    ap.add_argument("--compliance", type=float, default=0.2)
    a = ap.parse_args()
    if a.key in (7, 9):
        raise SystemExit("keys 7 and 9 are not for this tool")
    import torch

    torch.set_num_threads(1)
    follower = None if a.model == PAIR else ce.make_seat(a.model)
    seat = 1 - a.leader_seat
    params = run_params(getattr(follower, "cfg", {}), "spec")
    env = TidyCarryEnv(task_of(a.kind), params, record=True)
    rng = np.random.default_rng(1234)
    trips = []
    for i, sc in enumerate(eval_scenes(a.kind, a.n, params, a.key)):
        obs, info = env.reset(scene=sc)
        if follower is not None:
            follower.reset(env, seat, rng)
        pilot = Pilot(sc, params, MARGINS, KNOWN_RANGE, v_max=0.42, wait=0.25, replan_lag=None,
                      follow={"look": 0.5, "dv": 5})
        side, events = None, []
        while True:
            tw = pilot.twist(env)
            if pilot.plans == 1 and pilot.stuck:  # no route at the start
                break
            if env.time == 0:
                side = route_side(sc, pilot.tracker.p)
            act = teacher_actions(env, tw, a.compliance)
            if follower is not None:
                act[seat] = follower.act(env, ce.policy_obs(env, obs, None))
            act = np.clip(act, -1.0, 1.0).astype(np.float32)
            obs, _, term, trunc, info = env.step(act)
            if follower is not None:
                follower.push(obs, act)
            events += list(info["events"])
            if term or trunc:
                break
        if pilot.plans == 1 and pilot.stuck:
            trips.append({"i": i, "seed": sc.seed, "outcome": "skipped", "skipped": True,
                          "time": None, "post_side": None, "route_side": None})
            print(i, "skipped: the leader has no route at the start", flush=True)
            continue
        row = {"i": i, "skipped": False, **describe(env, info, env.frames, events)}
        row["phase"] = phase(row)
        row.update(ce.arrival(env))
        row.update({"route_side": side, "plans": pilot.plans, "no_route_plans": pilot.stuck,
                    "n_obst": len(sc.obstacles),
                    "events": [e for e in events if not e.startswith("touch")][:6]})
        trips.append(row)
        print(i, row["outcome"], row["phase"], row["time"], "bar", row["post_side"], "route",
              side, flush=True)
    count = Counter(t["outcome"] for t in trips)
    Path(a.out).write_text(json.dumps({"meta": {k: v for k, v in vars(a).items() if k != "out"},
                                       "success": count["success"], "n": len(trips),
                                       "outcomes": dict(count), "trips": trips}))
    print(dict(count), flush=True)
    print(f"{a.kind} key {a.key} leader seat {a.leader_seat}: {count['success']}/{len(trips)}",
          flush=True)


if __name__ == "__main__":
    main()
