"""Who starts at the front end of the bar, and what that does to the outcome. Plays nothing.

    python arena_front.py --trips DIR --meta arena_meta.json --runner ARENA_CODE/experiments/arena --out arena_front.json

A look made after the results were opened (exploratory; ../ARENA_METRICS.md does not list it).

The scenes of the run are rebuilt with the runner's own function (`run.scenes_of`, the key from the meta file); no
environment is made and nothing is stepped. Robot i holds `ends[i]` (run.py), and robot 1 starts at
centre + offset * (cos yaw, sin yaw) (the environment's reset), so robot 1 starts nearer the goal where the bar's
direction points at the goal. A scene has a front end where |cos(bar, way to the goal)| > 0.3; the other scenes
(bar across the way) are left out; 0.3 lets the bar stand up to 73 degrees off the way. A robot with its own copy is left
out, as in the arena's tables. Every scene is played in both seat orders, so "A in front" and "B in front"
are the same scenes and the same robots. The swap moves both robots, so the split says what the pair does with each
robot in front, not what either robot does alone; and the robot named at a collision is the one that touched, which
need not be the one that steered there.

Third look, "ends": how the trips ended (success, collision, detach = the bar torn loose, timeout) by the design in front and
the design at the rear, on the scenes with a front end; and of all time-outs of the run, how many end with the bar's
centre within 1 m of the goal ("timeouts").

Fourth look, "ways": whose side of the first obstacle with a choice a mixed pair passes. A run's own side in a scene is
the side its pair with its own copy passed there (the runner's own rule for sides, `sides.replayed_sides`; a run whose
own-copy trips did not pass, or passed on different sides, has none). A trip of two designs counts when the two runs' own
sides differ and the trip passed that obstacle; "first" = it passed on the first-named design's own side. Counted over
all three tasks, and split by which of the two starts in front.

Second look, "settle": for a design with a family of partners, how many trips bring the bar's centre within 1 m of the
goal at one of its recorded points (5 a second), and how many of those end in success (the bar at rest at the goal).
All 64 scenes, both seat orders.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

ALONG = 0.3
ARRIVED = 1.0  # m from the goal
LETTER = {"A Ryan final": "A", "B Lucas final": "B", "C Ryan only-led": "C", "D Lucas self-play": "D"}
TASKS = ("T1", "T4", "T8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--trips", type=Path, required=True)
    ap.add_argument("--meta", type=Path, required=True)
    ap.add_argument("--runner", type=Path, required=True, help="experiments/arena of the commit that played the run")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    sys.path.insert(0, str(a.runner))
    from run import scenes_of  # noqa: E402
    from agents import ROUTES  # noqa: E402
    from sides import replayed_sides  # noqa: E402

    meta = json.loads(a.meta.read_text())
    key, per_task = meta["manifest"]["key"], meta["scenes_per_task"]
    design = {e["id"]: LETTER[e["group"]] for e in meta["entries"].values() if e["group"] in LETTER}
    front, goal = {}, {}
    family = {e["id"]: e["group"] for e in meta["entries"].values()}
    settle = defaultdict(lambda: {"trips": 0, "arrived": 0, "success": 0, "collision": 0})  # task, design, partner family
    for task in TASKS:
        for i, sc in enumerate(scenes_of(task, per_task, key)):
            gx, gy = sc.goal[0] - sc.start_center[0], sc.goal[1] - sc.start_center[1]
            c = (gx * math.cos(sc.start_yaw) + gy * math.sin(sc.start_yaw)) / math.hypot(gx, gy)
            front[task, i] = 1 if c > ALONG else 0 if c < -ALONG else None
            goal[task, i] = sc.goal
    # task, design in front, design at the rear; front_hit = trips that ended with the front robot named at a collision
    pairs = defaultdict(lambda: {"success": 0, "front_hit": 0, "trips": 0})
    hits = defaultdict(lambda: {"hit": 0, "trips": 0})  # task, design, place: trips this robot ended by hitting something
    seen = 0
    ends = defaultdict(lambda: defaultdict(int))  # task, design in front, design at the rear: how the trips ended
    timeouts = {"trips": 0, "near_goal": 0}  # every time-out of the run; near = the last recorded point within ARRIVED of the goal
    for f in sorted(a.trips.glob("T*__*.jsonl")):
        lines = f.read_text().splitlines()
        assert json.loads(lines[0])["key"] == key, f
        for line in lines[1:]:
            t = json.loads(line)
            seen += 1
            d = [design.get(x) for x in t["ends"]]
            gx, gy = goal[t["task"], t["i"]]
            if t["outcome"] == "timeout":
                timeouts["trips"] += 1
                timeouts["near_goal"] += math.hypot(t["bar_xy"][-1][0] - gx, t["bar_xy"][-1][1] - gy) < ARRIVED
            for robot in (0, 1):
                if d[robot] and t["ends"][0] != t["ends"][1]:
                    k = settle[t["task"], d[robot], family[t["ends"][1 - robot]]]
                    k["trips"] += 1
                    k["arrived"] += min(math.hypot(x - gx, y - gy) for x, y in t["bar_xy"]) < ARRIVED
                    k["success"] += t["outcome"] == "success"
                    k["collision"] += t["outcome"] == "collision"
            at = front[t["task"], t["i"]]
            if None in d or at is None or t["ends"][0] == t["ends"][1]:  # a robot with its own copy is not a pair of runs
                continue
            p = pairs[t["task"], d[at], d[1 - at]]
            p["success"] += t["outcome"] == "success"
            p["trips"] += 1
            p["front_hit"] += t["end_event"].startswith("collision") and t["end_event"].endswith(f"robot{at}")
            ends[t["task"], d[at], d[1 - at]][t["outcome"]] += 1
            ends[t["task"], d[at], d[1 - at]]["trips"] += 1
            for robot in (0, 1):
                h = hits[t["task"], d[robot], "front" if robot == at else "rear"]
                h["trips"] += 1
                h["hit"] += t["end_event"].startswith("collision") and t["end_event"].endswith(f"robot{robot}")
    # ---- whose side: the first decision of each scene with a choice
    routes = {(task, i): ROUTES.get(sc) for task in TASKS for i, sc in enumerate(scenes_of(task, per_task, key))}
    first = {}  # (task, i, ends) -> side at the first decision, 0 = not passed
    kept = []
    for f in sorted(a.trips.glob("T*__*.jsonl")):
        for line in f.read_text().splitlines()[1:]:
            t = json.loads(line)
            r = routes[t["task"], t["i"]]
            if r.n_decisions == 0 or None in [design.get(x) for x in t["ends"]]:
                continue
            side = int(replayed_sides(r, t["bar_xy"])[0])
            kept.append((t, side))
            if t["ends"][0] == t["ends"][1]:
                first.setdefault((t["task"], t["i"], t["ends"][0]), []).append(side)
    own = {k: v[0] for k, v in first.items() if v[0] != 0 and len(set(v)) == 1}
    ways = defaultdict(lambda: defaultdict(int))  # (first design, second design), where the first starts -> counts
    for t, side in kept:
        e = t["ends"]
        if e[0] == e[1]:
            continue
        mine = [own.get((t["task"], t["i"], x)) for x in e]
        if None in mine:
            continue
        at = front[t["task"], t["i"]]
        for x, y in ((0, 1), (1, 0)):
            if (design[e[x]], design[e[y]]) not in (("A", "B"), ("A", "D"), ("A", "A"), ("B", "B")) or (design[e[x]] == design[e[y]] and x == 1):
                continue
            where = "across" if at is None else "first in front" if at == x else "second in front"
            for place in (where, "all"):
                k = ways[f"{design[e[x]]} with {design[e[y]]}", place]
                k["both_have_a_side"] += 1
                if mine[x] == mine[y]:
                    continue
                k["sides_differ"] += 1
                k["torn_loose"] += t["outcome"] == "detach"
                k["success"] += t["outcome"] == "success"
                if side:
                    k["passed"] += 1
                    k["on_first"] += side == mine[x]
                    k["scene:%s:%d" % (t["task"], t["i"])] += 1

    out = {"exploratory": True, "source": {k: meta["manifest"][k] for k in ("key", "commit", "config_sha256")}, "along": ALONG, "trips_read": seen,
           "scenes_with_front": {t: sum(front[t, i] is not None for i in range(per_task)) for t in TASKS},
           "pairs": {t: {f"{x} in front of {y}": v | {"rate": 100 * v["success"] / v["trips"], "front_hit_rate": 100 * v["front_hit"] / v["trips"]}
                         for (tt, x, y), v in sorted(pairs.items()) if tt == t} for t in TASKS},
           "hits": {t: {f"{x} at the {place}": v | {"rate": 100 * v["hit"] / v["trips"]}
                        for (tt, x, place), v in sorted(hits.items()) if tt == t} for t in TASKS},
           "ends": {t: {f"{x} in front of {y}": dict(sorted(v.items())) for (tt, x, y), v in sorted(ends.items()) if tt == t} for t in TASKS},
           "timeouts": timeouts,
           "ways": {pair: {place: {k: v for k, v in c.items() if not k.startswith("scene:")} | {"scenes": sum(k.startswith("scene:") for k in c)}
                           for (p, place), c in sorted(ways.items()) if p == pair} for pair in sorted({p for p, _ in ways})},
           "arrived_m": ARRIVED,
           "settle": {t: {f"{x} with {fam}": v | {"arrived_rate": 100 * v["arrived"] / v["trips"], "settled_of_arrived": 100 * v["success"] / v["arrived"],
                                                    "collision_rate": 100 * v["collision"] / v["trips"]}
                          for (tt, x, fam), v in sorted(settle.items()) if tt == t and v["arrived"]} for t in TASKS}}
    a.out.write_text(json.dumps(out, indent=1) + "\n")
    for t in TASKS:
        print(t, out["scenes_with_front"][t], "scenes;", ", ".join(f"{k}: {out['pairs'][t][k]['rate']:.1f}%" for k in ("A in front of B", "B in front of A")))


if __name__ == "__main__":
    main()
