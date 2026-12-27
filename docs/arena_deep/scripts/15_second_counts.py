# Run: ~/agent-workbench/worktrees/who-leads/unified-env/.venv/bin/python ~/agent-workbench/scratch/who-leads/orch/arena_deep/scripts/15_second_counts.py
"""Second counts of the main new numbers, straight from the raw trip files and the scene JSON, with
code that shares nothing with scripts 02-14 except the scene file (no trips.npz, no lib helpers).
Writes tables/checks_15.json.

1. "In front" two ways: the cosine rule of 06_front_rear.py against plain distances (which robot's
   start position is nearer the goal), for all 192 scenes.
2. A x B success by who starts in front (T1, T4, T8), recounted with the distance rule.
3. Front x rear success matrix (4 x 4 designs) recounted, compared cell by cell with
   tables/front_rear_matrix.csv.
4. Time-outs: how many ended within 1 m of the goal, recounted.
5. Who hit in A x B collisions, recounted (compare tables/collision_who.csv).
6. keep run x D: of the trips that came within 1 m of the goal, the share that succeeded (T1).
"""
import csv
import glob
import json
import math
import os
from collections import Counter, defaultdict

ROOT = os.path.expanduser("~/agent-workbench/scratch/who-leads/orch")
SC = json.load(open(f"{ROOT}/arena_deep/tables/scenes_2026.json"))["scenes"]
GRP = {}
res = {}


def letter(g):
    return g[0] if g[0] in "ABCD" and g[1] == " " else g


# 1 ---------------------------------------------------------------------------------------------------
agree = disagree = 0
front_of = {}
for tk, scs in SC.items():
    for sc in scs:
        g = sc["goal"]
        d0, d1 = math.dist(sc["robot0_start"], g), math.dist(sc["robot1_start"], g)
        yaw = sc["start"]["bar_yaw"]
        s, gl = sc["start"]["bar_center"], sc["goal"]
        L = math.dist(s, gl)
        cos = (math.cos(yaw) * (gl[0] - s[0]) + math.sin(yaw) * (gl[1] - s[1])) / L
        byc = 1 if cos > 0.3 else (0 if cos < -0.3 else -1)
        front_of[(tk, sc["i"])] = byc
        if byc >= 0:
            ok = (d1 < d0) == (byc == 1)
            agree += ok
            disagree += not ok
res["front_rule_scenes_along"] = agree + disagree
res["front_rule_agrees_with_distance_rule"] = agree
res["front_rule_disagrees"] = disagree
res["scenes_across"] = {tk: sum(front_of[(tk, i)] < 0 for i in range(64)) for tk in SC}

# raw pass ---------------------------------------------------------------------------------------------
ab = defaultdict(Counter)
mat = defaultdict(Counter)
to_total = to_near = 0
hit = defaultdict(Counter)
keepd = defaultdict(Counter)
for f in sorted(glob.glob(f"{ROOT}/arena_out_2026/trips/*.jsonl")):
    with open(f) as fh:
        head = json.loads(fh.readline())
        for e in head["entries"]:
            GRP[e["id"]] = letter(e["group"])
        tk = head["task"]
        for line in fh:
            t = json.loads(line)
            e0, e1 = t["ends"]
            g0, g1 = GRP[e0], GRP[e1]
            sc = SC[tk][t["i"]]
            fr = front_of[(tk, t["i"])]
            ok = t["outcome"] == "success"
            if t["outcome"] == "timeout":
                to_total += 1
                to_near += math.dist(t["bar_xy"][-1], sc["goal"]) <= 1.0
            if {g0, g1} == {"A", "B"}:
                who = "across" if fr < 0 else (g0, g1)[fr]
                ab[(tk, who)]["n"] += 1
                ab[(tk, who)]["success"] += ok
                if t["outcome"] == "collision":
                    ev = t["end_event"].split(":")[1].split("/")
                    if ev[0] == "bar":
                        hit[tk]["bar"] += 1
                    elif ev[1].startswith("robot") and t["end_event"].startswith("collision"):
                        hit[tk][(g0, g1)[int(ev[1][-1])] + ("_wall" if ev[0].startswith("arena") else "_obstacle")] += 1
            if g0 in "ABCD" and g1 in "ABCD" and len(g0) == 1 and len(g1) == 1 and fr >= 0:
                a, b = ((g1, g0) if fr == 1 else (g0, g1))
                mat[(tk, a, b)]["n"] += 1
                mat[(tk, a, b)]["success"] += ok
            if tk == "T1" and {g0, g1} == {"B", "D"}:
                keep = e0 if g0 == "B" else e1
                if min(math.dist(p, sc["goal"]) for p in t["bar_xy"]) <= 1.0:
                    keepd[keep]["reached"] += 1
                    keepd[keep]["settled"] += ok
res["AxB_success_by_front"] = {f"{tk} {w}": [c["success"], c["n"], round(c["success"] / c["n"], 4)] for (tk, w), c in sorted(ab.items())}
res["AxB_who_hit"] = {tk: dict(c) for tk, c in hit.items()}
res["timeouts"] = to_total
res["timeouts_ended_within_1m_of_goal"] = to_near
res["keep_with_D_T1_settled_of_reached"] = {k: [c["settled"], c["reached"], round(c["settled"] / c["reached"], 4)] for k, c in sorted(keepd.items())}
# 3: compare with the table of 06
ref = list(csv.DictReader(open(f"{ROOT}/arena_deep/tables/front_rear_matrix.csv")))
same = diff = 0
for r in ref:
    if r["which"] != "all":
        continue
    c = mat[(r["task"], r["front"], r["rear"])]
    if c["n"] == int(r["n"]) and c["success"] == int(r["success"]):
        same += 1
    else:
        diff += 1
res["front_rear_matrix_cells_equal"] = same
res["front_rear_matrix_cells_different"] = diff
json.dump(res, open(f"{ROOT}/arena_deep/tables/checks_15.json", "w"), indent=1)
print(json.dumps(res, indent=1))
