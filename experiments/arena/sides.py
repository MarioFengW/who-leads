"""Did the pair go the way Ryan's insisting partners wanted? The README's "Rules fixed before key
2026 is played", applied to a finished arena.

    python experiments/arena/sides.py CONFIG.toml --out DIR [--only X | X::Y]

Reads DIR/*.jsonl and refuses what aggregate.py refuses. Writes DIR/arena_sides.csv: one line per
task, row entry, column entry and end held by the row entry, for the columns whose partner insists
on a side. With --only it writes arena_sides_partial.csv instead. Plays nothing.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
import plan
from agents import FREE_ROWS, ROUTES, forced_sides
from run import scenes_of

from who_leads.envs.tidycarry.env import OUTCOMES
from who_leads.rolecarry.routes import DecisionTracker

SUCCESS = "success"
if SUCCESS not in OUTCOMES:
    raise SystemExit(f"the env has no outcome {SUCCESS!r}: {OUTCOMES}")


def replayed_sides(routes, bar_xy) -> np.ndarray:
    """The side of each decision the bar centre passed on, from the recorded points in order."""
    tracker = DecisionTracker(routes)
    for point in bar_xy:
        tracker.update(point)
    return tracker.sides


def went_partners_way(sides, wanted: dict[int, float]) -> bool:
    """As `followed` in Ryan's v3.py; a decision never reached has side 0, so it is not followed."""
    return all(sides[j] == side for j, side in wanted.items())


def count(cfg: dict, trips: list[dict], task: str, partner_row: str) -> dict[str, int]:
    scenes = scenes_of(task, cfg["scenes_per_task"], cfg["key"])
    names = ("n_all", "success_all", "n_choice", "success_choice")
    n = dict.fromkeys((*names, "followed_choice", "followed_success_choice"), 0)
    for t in trips:
        scene, success = scenes[t["i"]], t["outcome"] == SUCCESS
        if t["seed"] != scene.seed:
            plan.refuse(f"{task} trip {t['i']}: seed {t['seed']}, but the scene has {scene.seed}")
        if t["outcome"] not in OUTCOMES:
            plan.refuse(f"{task} trip {t['i']}: unknown outcome {t['outcome']!r}")
        n["n_all"] += 1
        n["success_all"] += success
        routes = ROUTES.get(scene)
        if routes.n_decisions > 0:
            sides = replayed_sides(routes, t["bar_xy"])
            followed = went_partners_way(sides, forced_sides(partner_row, routes))
            n["n_choice"] += 1
            n["success_choice"] += success
            n["followed_choice"] += followed
            n["followed_success_choice"] += followed and success
    return n


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--out", required=True)
    ap.add_argument("--only", action="append", default=[], help="count these cells only")
    a = ap.parse_args()
    cfg, out = plan.load_config(a.config), Path(a.out)
    _, found = plan.read_arena(cfg, out, a.only)
    lines = []
    for task in cfg["tasks"]:
        for r in cfg["rows"]:
            for c in cfg["columns"]:
                cell, entry = plan.cell_of(cfg, task, r, c), cfg["entries"][c]
                if cell not in found:  # left out by --only
                    continue
                if entry["kind"] != "ryan_role_script" or entry["row"] in FREE_ROWS:
                    continue
                for end in (0, 1):
                    trips = [t for t in found[cell] if t["ends"][end] == r]
                    who = {"task": task, "row_id": r, "col_id": c, "row_seat": end}
                    lines.append(who | count(cfg, trips, task, entry["row"]))
    if not lines:
        plan.refuse("none of these cells has a partner that insists on a side")
    path = out / ("arena_sides_partial.csv" if a.only else "arena_sides.csv")
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, list(lines[0]))
        w.writeheader()
        w.writerows(lines)
    print(f"{path}: {len(lines)} lines")


if __name__ == "__main__":
    main()
