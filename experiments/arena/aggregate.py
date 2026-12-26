"""Count the outcomes of a finished arena.

    python experiments/arena/aggregate.py CONFIG.toml --out DIR [--only X | X::Y]

Reads DIR/*.jsonl and writes DIR/arena.csv (one line per task, row entry, column entry and end held
by the row entry) and DIR/arena_meta.json. Stops with a list if any cell is missing or partial.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import plan

from who_leads.envs.tidycarry.env import OUTCOMES


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--out", required=True)
    ap.add_argument("--only", action="append", default=[], help="count these cells only")
    a = ap.parse_args()
    cfg, out = plan.load_config(a.config), Path(a.out)
    found, bad = {}, []
    for cell in plan.cells(cfg, a.only):
        try:
            found[cell] = plan.read_cell(cfg, cell, out)
        except plan.Partial as e:
            bad.append(str(e))
    if bad or not found:
        raise SystemExit("\n".join([f"NOT WRITTEN: {len(bad)} cells missing or partial", *bad]))

    lines = []
    for task in cfg["tasks"]:
        for r in cfg["rows"]:
            for c in cfg["columns"]:
                cell = plan.cell_of(cfg, task, r, c)
                if cell not in found:  # left out by --only
                    continue
                row, col = cfg["entries"][r], cfg["entries"][c]
                for end in ["both"] if r == c else [0, 1]:  # own copy: each trip has it at both
                    trips = [t for t in found[cell][1] if r == c or t["ends"][end] == r]
                    count = Counter(t["outcome"] for t in trips)
                    if set(count) - set(OUTCOMES):
                        raise SystemExit(f"{cell.name}: unknown outcome in {dict(count)}")
                    lines.append(
                        {
                            "task": task,
                            "row_id": r,
                            "row_group": row["group"],
                            "row_run": row["run"],
                            "col_id": c,
                            "col_group": col["group"],
                            "col_run": col.get("run", ""),
                            "row_seat": end,
                            "own_copy": int(r == c),
                            "n": len(trips),
                            **{o: count[o] for o in OUTCOMES},
                        }
                    )
    with open(out / "arena.csv", "w", newline="") as f:
        w = csv.DictWriter(f, list(lines[0]))
        w.writeheader()
        w.writerows(lines)

    headers = [h for h, _ in found.values()]
    same = ("commit", "config_sha256", "versions")
    seen = {k: sorted({json.dumps(h[k]) for h in headers}) for k in same}
    for k, values in seen.items():
        if len(values) > 1:
            print(f"WARNING: the cells were played with {len(values)} different {k}: {values}")
    groups = {}
    for e in cfg["entries"].values():
        groups.setdefault(e["group"], []).append(e["id"])
    meta = {
        "key": cfg["key"],
        "scenes_per_task": cfg["scenes_per_task"],
        "tasks": cfg["tasks"],
        "only": a.only,
        "groups": groups,
        "entries": cfg["entries"],
        "met_in_training": cfg["met_in_training"],
        "dates": [min(h["date"] for h in headers), max(h["date"] for h in headers)],
        **{k: [json.loads(v) for v in values] for k, values in seen.items()},
    }
    (out / "arena_meta.json").write_text(json.dumps(meta, indent=1) + "\n")
    print(f"{out / 'arena.csv'}: {len(lines)} lines from {len(found)} cells")


if __name__ == "__main__":
    main()
