# Run: ~/agent-workbench/worktrees/who-leads/unified-env/.venv/bin/python ~/agent-workbench/scratch/who-leads/orch/arena_deep/scripts/07_sides_analysis.py
"""Sides and decisions for all pairs (from tables/decisions.csv of 03_sides.py).

Writes
- tables/sides_classes.csv: per task and pair class, on scenes with a choice: how many trips passed
  the first decision, on the shorter side or the longer one, how many changed side on the approach,
  and the outcome for each.
- tables/sides_conflict.csv: "own side" of a run at a decision = the side its own-copy pair passed
  on that scene (one deterministic trip). For a mixed pair, the two runs' own sides agree or differ;
  when they differ, whose own side did the mixed pair pass on (by who started in front), and how
  did the trip end. Only the first decision (j = 0) of each scene, and only scenes where both own
  copies got past it.
- tables/sides_shorter_own.csv: how often each run's own-copy pair takes the shorter side.
"""
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import lib  # noqa: E402

T = lib.load_trips()
BY = lib.class_index(T)
task, out = T["task"].astype(str), T["outcome"].astype(str)
e0, e1, g0, g1 = (T[k].astype(str) for k in ("end0", "end1", "g0", "g1"))
FRONT = np.load(lib.TAB / "front.npz")["front_seat"]
DEC = lib.read_csv(lib.TAB / "decisions.csv")
D0 = {int(r["trip"]): r for r in DEC if r["j"] == "0"}
DALL = defaultdict(list)
for r in DEC:
    DALL[int(r["trip"])].append(r)
OUTS = ("success", "collision", "detach", "timeout")

rows = []
for (tk, c), idx in sorted(BY.items()):
    ch = [k for k in idx if k in D0]
    if not ch:
        continue
    cnt = Counter()
    for k in ch:
        r = D0[k]
        side, sh = int(r["side"]), int(r["shorter_side"])
        if side == 0:
            cat = "not_passed"
        elif sh == 0:
            cat = "equal"
        else:
            cat = "shorter" if side == sh else "longer"
        cnt[(cat, "n")] += 1
        cnt[(cat, out[k])] += 1
        if int(r["reached_window"]):
            cnt[("window", "n")] += 1
            cnt[("window", "changed")] += int(r["changed_side"])
            cnt[("changed" if int(r["changed_side"]) else "steady", "n")] += 1
            cnt[("changed" if int(r["changed_side"]) else "steady", out[k])] += 1
        # every decision of the scene
        for rr in DALL[k]:
            if int(rr["side"]) != 0 and int(rr["shorter_side"]) != 0:
                cnt[("alldec", "n")] += 1
                cnt[("alldec", "shorter")] += int(rr["took_shorter"])
    n = len(ch)
    passed = cnt[("shorter", "n")] + cnt[("longer", "n")] + cnt[("equal", "n")]

    def sh(a, b):
        return round(cnt[a] / cnt[b], 4) if cnt[b] else ""

    rows.append({
        "task": tk, "class": c, "trips_choice": n, "scenes": len({int(T["i"][k]) for k in ch}),
        "not_passed": cnt[("not_passed", "n")], "not_passed_share": round(cnt[("not_passed", "n")] / n, 4),
        **{"not_passed_" + o: cnt[("not_passed", o)] for o in ("collision", "detach", "timeout")},
        "passed": passed, "shorter": cnt[("shorter", "n")], "longer": cnt[("longer", "n")],
        "shorter_share_of_passed": round(cnt[("shorter", "n")] / max(cnt[("shorter", "n")] + cnt[("longer", "n")], 1), 4),
        "success_if_shorter": sh(("shorter", "success"), ("shorter", "n")),
        "success_if_longer": sh(("longer", "success"), ("longer", "n")),
        "collision_if_shorter": sh(("shorter", "collision"), ("shorter", "n")),
        "collision_if_longer": sh(("longer", "collision"), ("longer", "n")),
        "changed_side_share": sh(("window", "changed"), ("window", "n")),
        "n_changed": cnt[("changed", "n")], "success_if_changed": sh(("changed", "success"), ("changed", "n")),
        "success_if_steady": sh(("steady", "success"), ("steady", "n")),
        "all_decisions_passed": cnt[("alldec", "n")], "all_decisions_shorter_share": sh(("alldec", "shorter"), ("alldec", "n")),
    })
lib.write_csv(lib.TAB / "sides_classes.csv", rows)

# ---- own side of every run on every choice scene ----------------------------------------------------
own = {}
for k in np.nonzero(e0 == e1)[0]:
    if k in D0:
        own[(task[k], e0[k], int(T["i"][k]))] = (int(D0[k]["side"]), int(D0[k]["shorter_side"]), out[k])
orow = []
for tk in lib.TASKS:
    for e in sorted({k[1] for k in own}):
        v = [x for (t, ee, _), x in own.items() if t == tk and ee == e]
        passed = [x for x in v if x[0] != 0 and x[1] != 0]
        orow.append({"task": tk, "run": e, "choice_scenes": len(v), "passed": len(passed),
                     "shorter_share": round(float(np.mean([x[0] == x[1] for x in passed])), 4) if passed else "",
                     "right_share": round(float(np.mean([x[0] == 1 for x in passed])), 4) if passed else ""})
lib.write_csv(lib.TAB / "sides_shorter_own.csv", orow)

# ---- conflicts ---------------------------------------------------------------------------------------
crow = []
for X, Y in (("A", "B"), ("A", "D"), ("B", "D"), ("A", "C"), ("B", "C"), ("C", "D"), ("A", "A"), ("B", "B"), ("D", "D")):
    for tk in lib.TASKS:
        sel = np.nonzero((task == tk) & (e0 != e1) & (((g0 == X) & (g1 == Y)) | ((g0 == Y) & (g1 == X))))[0]
        cnt = Counter()
        for k in sel:
            i = int(T["i"][k])
            if k not in D0:
                continue
            o0, o1 = own.get((tk, e0[k], i)), own.get((tk, e1[k], i))
            if not o0 or not o1 or o0[0] == 0 or o1[0] == 0:
                cnt[("no_own_side", "n")] += 1
                cnt[("no_own_side", out[k])] += 1
                continue
            side = int(D0[k]["side"])
            kind = "agree" if o0[0] == o1[0] else "differ"
            cnt[(kind, "n")] += 1
            cnt[(kind, out[k])] += 1
            if side == 0:
                cnt[(kind, "not_passed")] += 1
                continue
            if kind == "agree":
                cnt[("agree", "took_common")] += side == o0[0]
                cnt[("agree", "passed")] += 1
            else:
                cnt[("differ", "passed")] += 1
                sx = o0[0] if g0[k] == X else o1[0]  # X's own side (for X == Y: end 0's)
                if X == Y:
                    sx = o0[0]
                tookx = side == sx
                cnt[("differ", "took_first")] += tookx
                cnt[("differ", "took_first_success")] += tookx and out[k] == "success"
                cnt[("differ", "took_second_success")] += (not tookx) and out[k] == "success"
                if FRONT[k] >= 0:
                    fo = (o0, o1)[FRONT[k]][0]
                    fg = (g0[k], g1[k])[FRONT[k]]
                    cnt[("differ", "front_known")] += 1
                    cnt[("differ", "took_front")] += side == fo
                    cnt[("differ", f"front_{fg}")] += 1
                    cnt[("differ", f"front_{fg}_took_front")] += side == fo
        if cnt[("agree", "n")] + cnt[("differ", "n")] == 0:
            continue

        def sh(a, b):
            return round(cnt[a] / cnt[b], 4) if cnt[b] else ""

        crow.append({
            "task": tk, "pair": f"{X}-{Y}", "first": X, "second": Y,
            "agree_n": cnt[("agree", "n")], "agree_success": sh(("agree", "success"), ("agree", "n")),
            "agree_collision": sh(("agree", "collision"), ("agree", "n")),
            "agree_took_common_side": sh(("agree", "took_common"), ("agree", "passed")),
            "differ_n": cnt[("differ", "n")], "differ_success": sh(("differ", "success"), ("differ", "n")),
            "differ_collision": sh(("differ", "collision"), ("differ", "n")),
            "differ_detach": sh(("differ", "detach"), ("differ", "n")),
            "differ_not_passed": cnt[("differ", "not_passed")], "differ_passed": cnt[("differ", "passed")],
            "differ_took_first_own_side": sh(("differ", "took_first"), ("differ", "passed")),
            "differ_success_when_first_side": sh(("differ", "took_first_success"), ("differ", "took_first")),
            "differ_took_front_own_side": sh(("differ", "took_front"), ("differ", "front_known")),
            "differ_front_known": cnt[("differ", "front_known")],
            f"differ_front_first_n": cnt[("differ", f"front_{X}")],
            f"differ_front_first_took_front": sh(("differ", f"front_{X}_took_front"), ("differ", f"front_{X}")),
            f"differ_front_second_n": cnt[("differ", f"front_{Y}")] if X != Y else "",
            f"differ_front_second_took_front": sh(("differ", f"front_{Y}_took_front"), ("differ", f"front_{Y}")) if X != Y else "",
            "no_own_side_n": cnt[("no_own_side", "n")], "no_own_side_success": sh(("no_own_side", "success"), ("no_own_side", "n")),
        })
lib.write_csv(lib.TAB / "sides_conflict.csv", crow)
print(len(rows), len(orow), len(crow))
