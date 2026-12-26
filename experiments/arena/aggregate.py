"""Count the outcomes of a finished arena.

    python experiments/arena/aggregate.py CONFIG.toml --out DIR [--only X | X::Y]

Reads DIR/*.jsonl and writes DIR/arena.csv (one line per task, row entry, column entry and end held
by the row entry) and DIR/arena_meta.json. Stops with a list if any cell is missing or partial, and
if anything was played with other code, config, models or packages than DIR/manifest.json says.
With --only it writes arena_partial.csv and arena_partial_meta.json instead.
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
    manifest, found, bad = plan.read_manifest(out, plan.identity(cfg)), {}, []
    if manifest is None:
        plan.refuse(f"{out} has no manifest.json: nothing was played there")
    pinned = {name: h for files in manifest["files"].values() for name, h in files.items()}
    if cfg["pinned"] and pinned != cfg["sha256"]:
        plan.refuse("the manifest's model files are not the ones the config expects")
    for cell in plan.cells(cfg, a.only):
        try:
            found[cell] = plan.read_cell(cfg, cell, out, manifest)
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
                    trips = [t for t in found[cell] if r == c or t["ends"][end] == r]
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
    name = "arena_partial" if a.only else "arena"
    with open(out / f"{name}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, list(lines[0]))
        w.writeheader()
        w.writerows(lines)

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
        "coverage": {"cells": len(found), "cells_of_full_config": len(manifest["cells"])},
        "manifest": manifest,
    }
    (out / f"{name}_meta.json").write_text(json.dumps(meta, indent=1) + "\n")
    print(f"{out / name}.csv: {len(lines)} lines from {len(found)} cells")


if __name__ == "__main__":
    main()
