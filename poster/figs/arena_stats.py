"""Read the arena's trip files and compute the measures of ../ARENA_METRICS.md. Plays nothing.

    python arena_stats.py --trips DIR --meta arena_meta.json [--sides arena_sides.csv] --out arena_stats.json

Needs numpy and scipy (the arena's environment has both; the poster's has no scipy).

DIR holds T*__X__Y.jsonl (a header line, then one line per trip; only task, ends, i, seed, outcome and time
are read). Which partners a design never met is derived from the meta file alone.

The bootstrap (section 3): in each draw every group of robots gets one resample of its runs, used
wherever that group appears (as the row or as the partner), and every task gets one resample of its scenes,
used by all its cells. Scripts are fixed. So any two numbers of one draw can be subtracted.
A robot with its own copy is never part of a pair of runs; in a design with itself, a draw that holds
only one run has no such pair and is left out of that interval.

R_insists counts only on scenes with a choice. arena_sides.csv gives counts, not the scenes, so the
scenes are solved for: the one set of scenes that reproduces all its counts. If there is more than one such
set, R_insists enters the draws with its rate per run, not resampled over scenes ("choice_scenes" says so).
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import zlib
from collections import Counter, defaultdict
from itertools import combinations, product
from pathlib import Path

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

DRAWS, SEED = 4000, 20261227
CHOICE_ONLY = "R_insists"
COMPARE = (("B Lucas final", "D Lucas self-play"), ("A Ryan final", "C Ryan only-led"), ("A Ryan final", "B Lucas final"))
MODELS = ("lucas_model", "ryan_model")


def stop(message: str) -> None:
    sys.exit(f"arena_stats: {message}")


# ---------------------------------------------------------------------------------------- reading
class Trips:
    """outcome[task][x, y] and time[task][x, y]: arrays (end held by x, scene); own copy: one row."""

    def __init__(self, folder: Path, meta: dict):
        self.n = meta["scenes_per_task"]
        self.outcome, self.time, self.files, self.total = defaultdict(dict), defaultdict(dict), 0, 0
        seeds, want = {}, meta.get("manifest", {})
        for path in sorted(folder.glob("T*__*.jsonl")):
            head, *lines = path.read_text().splitlines()
            head = json.loads(head)
            task, (x, y) = head["task"], (e["id"] for e in head["entries"])
            if path.stem != f"{task}__{x}__{y}":
                stop(f"{path.name}: its header says {task} {x} {y}")
            for k in ("key", "scenes_per_task", "commit", "config_sha256"):
                if k in want and head.get(k) != want[k]:
                    stop(f"{path.name}: {k} differs from the meta file")
            orders = [(x, y)] if x == y else [(x, y), (y, x)]
            out, time = np.full((len(orders), self.n), "", dtype=object), np.full((len(orders), self.n), np.nan)
            for t in map(json.loads, lines):
                k, i = orders.index(tuple(t["ends"])), t["i"]
                if out[k, i] or seeds.setdefault((task, i), t["seed"]) != t["seed"]:
                    stop(f"{path.name}: scene {i} twice, or with another seed than in the other files")
                out[k, i], time[k, i] = t["outcome"], t["time"]
            if (out == "").any():
                stop(f"{path.name}: {(out == '').sum()} trips missing")
            self.outcome[task][x, y], self.time[task][x, y] = out, time
            if x != y:
                self.outcome[task][y, x], self.time[task][y, x] = out[::-1], time[::-1]
            self.files, self.total = self.files + 1, self.total + out.size
        if meta.get("only"):
            stop("this is a partial arena")
        if "cells" in want and self.files != len(want["cells"]):
            stop(f"{self.files} trip files, but the arena has {len(want['cells'])} cells")

    def success(self, task: str, x: str, y: str) -> np.ndarray:
        """Per scene, the mean over the ends."""
        return (self.outcome[task][x, y] == "success").mean(axis=0)


class Arena:
    """Who is who, from the meta file."""

    def __init__(self, meta: dict, trips: Trips):
        self.entries, self.groups = meta["entries"], meta["groups"]
        self.met, self.roots = meta["met_in_training"], meta["same_root"]
        self.tasks = [t for t in meta["tasks"] if t in trips.outcome]
        tested = {x for t in self.tasks for x, y in trips.outcome[t] if x == y}  # own copies: only robots under test
        self.designs = [g for g, ids in self.groups.items() if set(ids) & tested]
        self.fixed = {e for e, v in self.entries.items() if v["kind"] not in MODELS}

    def why_not(self, design: str, e: str) -> str:
        """Why partner e is not a stranger to the design; '' = never met."""
        group = self.entries[e]["group"]
        if group == design:
            return "same design"
        if any({design, *self.groups[design]} & set(w) and {e, group} & set(w) for w in self.roots.values()):
            return "same root"
        return "met in training" if {e, group} & set(self.met.get(design, [])) else ""

    def families(self, design: str) -> dict[str, list[str]]:
        f = {g: [e for e in ids if not self.why_not(design, e)] for g, ids in self.groups.items()}
        return {g: ids for g, ids in f.items() if ids}

    def panel(self) -> dict[str, list[str]]:
        """Partners not under test that are strangers to every design."""
        f = {g: [e for e in ids if not any(self.why_not(d, e) for d in self.designs)]
             for g, ids in self.groups.items() if g not in self.designs}
        return {g: ids for g, ids in f.items() if ids}


def read_sides(path: Path, trips: Trips) -> list[dict]:
    rows = [{k: v if k in ("task", "row_id", "col_id") else int(v) for k, v in r.items()} for r in csv.DictReader(path.open())]
    for r in rows:
        got = (trips.outcome[r["task"]][r["row_id"], r["col_id"]][r["row_seat"]] == "success").sum()
        if got != r["success_all"]:
            stop(f"{path.name} does not belong to these trips: {r}")
    return rows


def choice_scenes(task: str, sides: list[dict], trips: Trips) -> tuple[np.ndarray | None, str]:
    """The scenes with a choice, as 0/1: the one set that gives every success_choice of the sides file."""
    rows, n = [r for r in sides if r["task"] == task], trips.n
    counts = {r["n_choice"] for r in rows}
    if len(counts) != 1:
        stop(f"{task}: n_choice differs between lines: {counts}")
    a = [np.ones(n)] + [(trips.outcome[task][r["row_id"], r["col_id"]][r["row_seat"]] == "success").astype(float) for r in rows]
    a, b = np.array(a), np.array([counts.pop()] + [r["success_choice"] for r in rows], float)

    def solve(*more):
        got = milp(np.zeros(n), constraints=[LinearConstraint(a, b, b), *more], integrality=np.ones(n), bounds=Bounds(0, 1),
                   options={"time_limit": 60})
        return got.status, None if got.x is None else np.round(got.x)

    status, f = solve()
    if status == 2:
        stop(f"{task}: no set of scenes gives the counts of the sides file")
    if f is None:
        return None, "not found in time: rate per run, scenes not resampled"
    status, _ = solve(LinearConstraint(1 - 2 * f, 1 - f.sum(), np.inf))  # any other set?
    if status == 2:
        return f, "scenes recovered from the counts (only one set fits)"
    return None, "several sets fit the counts: rate per run, scenes not resampled"


# -------------------------------------------------------------------------------------- estimates
class Est:
    """A number per training run of the row design, and the same number in every bootstrap draw."""

    def __init__(self, ids, runs, draws, few):
        self.ids, self.runs, self.draws, self.few = ids, np.asarray(runs, float), draws, few

    @staticmethod
    def mean_of(ests: list[Est]) -> Est:
        e = ests[0]
        return Est(e.ids, np.mean([x.runs for x in ests], axis=0), np.mean([x.draws for x in ests], axis=0), e.few)

    def out(self) -> dict:
        d = {"mean": pc(self.runs.mean()), "sd": pc(self.runs.std(ddof=1)) if len(self.runs) > 1 else None,
             "runs": {i: pc(v) for i, v in zip(self.ids, self.runs, strict=True)}}
        return d | {"ci95": None if self.few else interval(self.draws)}


def pc(x) -> float | None:
    return None if x is None or not np.isfinite(x) else round(100 * float(x), 3)


def interval(draws, scale=100) -> list[float] | None:
    d = draws[np.isfinite(draws)]
    return [round(scale * float(v), 3) for v in np.percentile(d, [2.5, 97.5])] if len(d) else None


def ratio(a, b):
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(b > 0, a / np.where(b > 0, b, 1), np.nan)


class Boot:
    def __init__(self, arena: Arena, trips: Trips, sides: list[dict] | None, draws: int):
        self.a, self.t, self.sides, self.draws = arena, trips, sides, draws
        self.weights, self.cells, self.choice = {}, {}, {}
        self.scenes = {t: self.rng(f"scenes {t}").multinomial(trips.n, np.full(trips.n, 1 / trips.n), draws).astype(float)
                       for t in arena.tasks}
        for t in arena.tasks if sides else []:
            if any(r["task"] == t for r in sides):
                self.choice[t] = choice_scenes(t, sides, trips)

    @staticmethod
    def rng(what: str):
        return np.random.default_rng([SEED, zlib.crc32(what.encode())])

    def members(self, ids: list[str]) -> np.ndarray:
        """(draw, member): how often each member was drawn. Scripts are fixed."""
        key = tuple(ids)
        if key not in self.weights:
            n = len(ids)
            self.weights[key] = (np.ones((self.draws, n)) if set(ids) <= self.a.fixed
                                 else self.rng(" ".join(key)).multinomial(n, np.full(n, 1 / n), self.draws).astype(float))
        return self.weights[key]

    def cell(self, task: str, x: str, y: str):
        """(success of x with y, the same in every draw); None if not played or not countable."""
        key = task, x, y
        if key not in self.cells:
            self.cells[key] = None
            if (x, y) in self.t.outcome[task]:
                s, w = self.t.success(task, x, y), self.scenes[task]
                if y != CHOICE_ONLY:
                    self.cells[key] = s.mean(), w @ s / self.t.n
                elif rows := [r for r in self.sides or [] if (r["task"], r["row_id"], r["col_id"]) == key and r["n_choice"]]:
                    rate = sum(r["success_choice"] for r in rows) / sum(r["n_choice"] for r in rows)
                    f, _ = self.choice[task]
                    self.cells[key] = rate, np.full(self.draws, rate) if f is None else ratio(w @ (s * f), w @ f)
        return self.cells[key]

    def table(self, task: str, design: str, partners: list[str]) -> Est | None:
        """Success of a design with a set of partners: members weigh the same, own copies left out."""
        rows = self.a.groups[design]
        cols = [c for c in partners if any(r != c and self.cell(task, r, c) for r in rows)]
        if not cols or (len(rows) == 1 and rows == cols):
            return None
        wr, wc = self.members(rows), self.members(cols)
        runs, num, den = [], np.zeros(self.draws), np.zeros(self.draws)
        for i, r in enumerate(rows):
            got = [(j, self.cell(task, r, c)) for j, c in enumerate(cols) if r != c]
            runs.append(np.mean([v for _, (v, _) in got]))
            for j, (_, d) in got:
                w = wr[:, i] * wc[:, j]
                num, den = num + w * np.nan_to_num(d), den + w * np.isfinite(d)
        return Est(rows, runs, ratio(num, den), len(rows) < 3)

    def teamwork(self, task: str, g: str, h: str) -> dict | None:
        """Trips on scenes that both robots finish with their own copy: how many still fail, and how."""
        ends, num, den, trips = Counter(), 0, 0, 0
        xs, ys = self.a.groups[g], self.a.groups[h]
        wx, wy, w = self.members(xs), self.members(ys), self.scenes[task]
        for (i, x), (j, y) in pairs(xs, ys):
            able = self.t.success(task, x, x) * self.t.success(task, y, y)
            o = self.t.outcome[task][x, y]
            ends.update(o[:, able > 0].ravel())
            k = wx[:, i] * wy[:, j]
            num, den = num + k * (w @ ((1 - self.t.success(task, x, y)) * able)), den + k * (w @ able)
            trips += o.size
        n = sum(ends.values())
        if not n:
            return {"trips": 0, "of_trips": trips, "fail": None, "ci95": None, "ended": {}}
        few = len(xs) < 3
        return {"trips": n, "of_trips": trips, "fail": pc(1 - ends["success"] / n),
                "ci95": None if few else interval(ratio(num, den)), "ended": dict(ends.most_common())}


def pairs(xs, ys):
    """Pairs of runs of two designs; within one design each pair once and no own copy."""
    return combinations(enumerate(xs), 2) if xs == ys else product(enumerate(xs), enumerate(ys))


# ---------------------------------------------------------------------------------------- measures
def pair_block(b: Boot, task: str, g: str, h: str) -> dict | None:
    est = b.table(task, g, b.a.groups[h])
    if est is None:
        return None
    xs, ys, ended, trips = b.a.groups[g], b.a.groups[h], Counter(), 0
    each = {}
    for (_, x), (_, y) in pairs(xs, ys):
        each[f"{x} {y}"] = b.cell(task, x, y)[0]
        ended.update(b.t.outcome[task][x, y].ravel())
        trips += b.t.outcome[task][x, y].size
    v = np.array(list(each.values()))
    failed = {k: n for k, n in ended.items() if k != "success"}
    d = est.out() | {
        "never_met": not b.a.why_not(g, ys[0]), "why_not": b.a.why_not(g, ys[0]),
        "run_pairs": {k: pc(x) for k, x in each.items()}, "pair_low": pc(v.min()), "pair_high": pc(v.max()),
        "pair_sd": pc(v.std(ddof=1)) if len(v) > 1 else None, "trips": trips, "ended": dict(ended.most_common()),
        "failed_ended": {k: pc(n / sum(failed.values())) for k, n in failed.items()},
        "teamwork": b.teamwork(task, g, h),
    }
    # against the partner's own level: the same average over the partner's own-copy cells
    if g != h:
        own = [b.cell(task, y, y) for y in ys]
        w = b.members(ys)
        level = np.mean([o[0] for o in own])
        draws = sum(w[:, j] * o[1] for j, o in enumerate(own)) / len(ys)
        d["partner_own_copy"] = pc(level)
        d["of_partner_own"] = pc(est.runs.mean() / level) if level else None
        d["of_partner_own_ci95"] = None if est.few else interval(ratio(est.draws, draws))
    return d


def scores(fams: dict[str, Est], panel: dict[str, Est]) -> dict:
    point = {f: e.runs.mean() for f, e in fams.items()}
    lo, hi = min(point, key=point.get), max(point, key=point.get)
    return {"stranger": Est.mean_of(list(fams.values())).out(), "panel": Est.mean_of(list(panel.values())).out() if panel else None,
            "worst": {"family": lo} | fams[lo].out(), "best": {"family": hi} | fams[hi].out(), "range": pc(point[hi] - point[lo])}


def difference(x: Est, y: Est) -> dict:
    return {"diff": pc(x.runs.mean() - y.runs.mean()), "ci95": interval(x.draws - y.draws)}


def compare(fx: dict[str, Est], fy: dict[str, Est], panel) -> dict:
    """Design x minus design y on the families both have, each with the same members."""
    d = {"families": {f: difference(fx[f], fy[f]) for f in fx if f in fy}}
    if d["families"]:
        both = list(d["families"])
        d["mean_of_these_families"] = difference(Est.mean_of([fx[f] for f in both]), Est.mean_of([fy[f] for f in both]))
    if panel[0]:
        d["panel"] = difference(*(Est.mean_of(list(p.values())) for p in panel))
    return d


def times(b: Boot, task: str, g: str) -> dict:
    """Seconds to the goal of the successful carries. `same_scene_diff`: stranger minus own copy, only on
    scenes the robot also finished with its own copy."""
    took, diff = defaultdict(list), []
    for r in b.a.groups[g]:
        own, ok = b.t.time[task][r, r][0], b.t.outcome[task][r, r][0] == "success"
        for (x, c), o in b.t.outcome[task].items():
            if x != r:
                continue
            t, good = b.t.time[task][x, c], o == "success"
            kind = "own copy" if c == r else "strangers" if not b.a.why_not(g, c) else "not strangers"
            took[kind].extend(t[good])
            if kind == "strangers":
                diff.extend((t - own)[good & ok])
    d = {k: {"n": len(v), "median_s": round(float(np.median(v)), 2), "mean_s": round(float(np.mean(v)), 2)} for k, v in took.items() if v}
    return d | {"same_scene_diff": {"n": len(diff), "median_s": round(float(np.median(diff)), 2)} if diff else None}


def profile(b: Boot, task: str, g: str) -> list[dict]:
    out = []
    for e in b.a.entries:
        if e not in b.a.groups[g] and (est := b.table(task, g, [e])):
            out.append({"partner": e, "group": b.a.entries[e]["group"], "why_not": b.a.why_not(g, e)} | est.out())
    return sorted(out, key=lambda r: -r["mean"])


def whose_way(b: Boot, task: str, g: str, partner: str) -> dict | None:
    rows = [r for r in b.sides if r["task"] == task and r["col_id"] == partner and r["row_id"] in b.a.groups[g]]
    n = sum(r["n_choice"] for r in rows)
    if not n:
        return None
    d = {"n_choice": n, "scenes": rows[0]["n_choice"], "why_not": b.a.why_not(g, partner)}
    for name in ("followed_choice", "success_choice", "followed_success_choice"):
        per = {i: sum(r[name] for r in rows if r["row_id"] == i) / sum(r["n_choice"] for r in rows if r["row_id"] == i)
               for i in b.a.groups[g]}
        v = np.array(list(per.values()))
        d[name.removesuffix("_choice")] = {"count": sum(r[name] for r in rows), "mean": pc(v.mean()),
                                           "sd": pc(v.std(ddof=1)) if len(v) > 1 else None, "runs": {i: pc(x) for i, x in per.items()}}
    return d


def analyse(folder: Path, meta: dict, sides_file: Path | None, draws: int = DRAWS) -> dict:
    trips = Trips(folder, meta)
    a = Arena(meta, trips)
    sides = read_sides(sides_file, trips) if sides_file else None
    b = Boot(a, trips, sides, draws)
    fams = {g: a.families(g) for g in a.designs}
    panel = a.panel()
    out = {"SIMULATED": True} if meta.get("SIMULATED") else {}
    out |= {
        "source": {"key": meta["key"], "scenes_per_task": trips.n, "trips": trips.total, "cells": trips.files,
                   "commit": meta.get("manifest", {}).get("commit"), "config_sha256": meta.get("manifest", {}).get("config_sha256")},
        "bootstrap": {"draws": draws, "seed": SEED, "choice_scenes": {t: how for t, (_, how) in b.choice.items()}},
        "tasks": a.tasks,
        "designs": {g: {"runs": a.groups[g], "never_met": fams[g],
                        "left_out": {e: w for e in a.entries if (w := a.why_not(g, e))}} for g in a.designs},
        "panel": panel,
    }
    per_task = {t: {g: {f: e for f, ids in fams[g].items() if (e := b.table(t, g, ids))} for g in a.designs} for t in a.tasks}
    on_panel = {t: {g: {f: e for f, ids in panel.items() if (e := b.table(t, g, ids))} for g in a.designs} for t in a.tasks}

    def all_tasks(x):  # families played on every task
        return {g: {f: Est.mean_of([x[t][g][f] for t in a.tasks]) for f in x[a.tasks[0]][g] if all(f in x[t][g] for t in a.tasks)}
                for g in a.designs}

    per_task["all"], on_panel["all"] = all_tasks(per_task), all_tasks(on_panel)
    out["families"] = {t: {g: {f: e.out() for f, e in x.items()} for g, x in v.items()} for t, v in per_task.items()}
    out["scores"] = {t: {g: scores(x, on_panel[t][g]) for g, x in v.items() if x} for t, v in per_task.items()}
    out["compare"] = {t: {f"{x} - {y}": compare(v[x], v[y], (on_panel[t][x], on_panel[t][y]))
                          for x, y in COMPARE if x in v and y in v} for t, v in per_task.items()}
    out["pairs"] = {t: {f"{g} | {h}": p for g in a.designs for h in a.designs if (p := pair_block(b, t, g, h))} for t in a.tasks}
    out["scripts_and_others_ended"] = {
        t: {f"{g} | {e}": dict(Counter(np.concatenate([trips.outcome[t][r, e].ravel() for r in a.groups[g]])).most_common())
            for g in a.designs for e in a.entries if a.entries[e]["group"] not in a.designs and (a.groups[g][0], e) in trips.outcome[t]}
        for t in a.tasks}
    out["time"] = {t: {g: times(b, t, g) for g in a.designs} for t in a.tasks}
    out["profile"] = {t: {g: profile(b, t, g) for g in a.designs} for t in a.tasks}
    if sides:
        insist = list(dict.fromkeys(r["col_id"] for r in sides))
        out["whose_way"] = {t: {p: {g: w for g in a.designs if (w := whose_way(b, t, g, p))} for p in insist} for t in a.tasks}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--trips", type=Path, required=True)
    ap.add_argument("--meta", type=Path, required=True)
    ap.add_argument("--sides", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--draws", type=int, default=DRAWS)
    a = ap.parse_args()
    out = analyse(a.trips, json.loads(a.meta.read_text()), a.sides, a.draws)
    a.out.write_text(json.dumps(out, indent=1) + "\n")
    for g, d in out["designs"].items():  # for a reader to check; never typed by hand
        print(f"{g} ({len(d['runs'])} runs) never met:")
        for f, ids in d["never_met"].items():
            print(f"    {f}: {', '.join(ids)}")
        print("    left out:", ", ".join(f"{e} ({w})" for e, w in d["left_out"].items()))
    print("common panel:", out["panel"])
    print("scenes with a choice:", out["bootstrap"]["choice_scenes"] if a.sides else f"no sides file, {CHOICE_ONLY} is left out")
    print(f"{a.out}: {out['source']['trips']} trips, {out['source']['cells']} cells, {a.draws} draws")


if __name__ == "__main__":
    main()
