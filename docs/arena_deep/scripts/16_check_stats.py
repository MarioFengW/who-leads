# Run: ~/agent-workbench/worktrees/who-leads/unified-env/.venv/bin/python ~/agent-workbench/scratch/who-leads/orch/arena_deep/scripts/16_check_stats.py
"""Cross-check of my per-pairing counts against the poster's arena_stats.json (computed by the
poster's own arena_stats.py): how each design pair's trips ended, and the "skill or teamwork"
count. Writes tables/checks_16.json."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import lib  # noqa: E402

S = json.loads((lib.POSTER / "arena_stats.json").read_text())["pairs"]
O = {(r["task"], r["class"]): r for r in lib.read_csv(lib.TAB / "pairing_outcomes.csv")}
TW = {(r["task"], r["pair"]): r for r in lib.read_csv(lib.TAB / "teamwork_by_front.csv") if r["front"] == "all"}
same = diff = tw_same = tw_diff = 0
bad = []
for tk, pairs in S.items():
    for key, v in pairs.items():
        a, b = (x.strip()[0] for x in key.split("|"))
        if a > b:
            continue  # each unordered pair once
        mine = O[(tk, f"{a}-{b}")]
        ok = all(int(mine[o]) == v["ended"].get(o, 0) for o in ("success", "collision", "detach", "timeout")) and int(mine["n"]) == v["trips"]
        same += ok
        diff += not ok
        if not ok:
            bad.append([tk, key, v["ended"], {o: mine[o] for o in ("success", "collision", "detach", "timeout")}])
        if (tk, f"{a}-{b}") in TW and "teamwork" in v:
            m = TW[(tk, f"{a}-{b}")]
            ok = int(m["trips_both_can"]) == v["teamwork"]["trips"] and abs(100 * float(m["fail_share"]) - v["teamwork"]["fail"]) < 0.01
            tw_same += ok
            tw_diff += not ok
res = {"design_pair_cells_compared": same + diff, "equal": same, "different": diff, "examples_of_difference": bad[:5],
       "teamwork_cells_compared": tw_same + tw_diff, "teamwork_equal": tw_same, "teamwork_different": tw_diff}
(lib.TAB / "checks_16.json").write_text(json.dumps(res, indent=1))
print(json.dumps(res, indent=1))
