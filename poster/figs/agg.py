"""Aggregates for the poster, all from poster/data/pairs.csv (written by data/build_dataset.py).

Unit of analysis: one training run (seed). A run's value is the mean over its 40M, 44M and 48M
checkpoints ("late-3"); within a checkpoint, partners are weighted equally (a partner and its
mirror image count as two partners, as in the project's score tables).
"""

from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "data" / "pairs.csv"
OUTCOMES = ["success", "collided", "grip_lost", "at_goal_unsettled", "wandering", "stalled_partway"]
EXAM = ("exam_r1", "exam_r5", "exam_r6", "exam_stored", "exam_r3_t8")  # validation scenes, key 8
AUDIT = ("audit_r4", "audit_r5", "audit_r6")  # diagnostic scenes, key 5
CONFIRM = ("confirm_key9", "confirm_key9_r9")  # fresh scenes, key 9
MARKS = ("40", "44", "48")


def load() -> list[dict]:
    rows = list(csv.DictReader(DATA.open()))
    for r in rows:
        for k in ["n", "key", *OUTCOMES]:
            r[k] = int(r[k])
    return rows


def _mean(xs):
    xs = list(xs)
    return sum(xs) / len(xs)


def per_seed(rows, arm, task, what, sources=EXAM, col="success") -> dict[str, float]:
    """late-3 percentage per seed. what: 'own' or 'partners'."""
    rr = [r for r in rows if r["arm"] == arm and r["task"] == task and r["source"] in sources and r["focal"]]
    out = {}
    for seed in sorted({r["seed"] for r in rr}):
        marks = []
        for mark in MARKS:
            x = [r for r in rr if r["seed"] == seed and r["mark"] == mark]
            if what == "own":
                x = [r for r in x if r["partner"] == "own"]
                if x:
                    marks.append(100 * sum(r[col] for r in x) / sum(r["n"] for r in x))
            else:
                by = defaultdict(lambda: [0, 0])
                for r in x:
                    if r["partner"] != "own":
                        by[(r["partner"], r["mirrored"])][0] += r[col]
                        by[(r["partner"], r["mirrored"])][1] += r["n"]
                if by:
                    marks.append(_mean(100 * s / n for s, n in by.values()))
        if marks:
            out[seed] = _mean(marks)
    return out


def by_family(rows, arm, task, sources, marks=None) -> dict[str, tuple[float, int]]:
    """Success % per partner family (a partner with its mirror, both seats): mean over seeds of the
    mean over that seed's checkpoints (all of them, or only `marks`). Returns {partner: (percent, number of seeds)}."""
    rr = [r for r in rows if r["arm"] == arm and r["task"] == task and r["source"] in sources and r["focal"]]
    if marks:
        rr = [r for r in rr if r["mark"] in marks]
    out = {}
    for p in sorted({r["partner"] for r in rr}):
        seeds = []
        for s in sorted({r["seed"] for r in rr}):
            ms = []
            for m in sorted({r["mark"] for r in rr if r["seed"] == s}):
                x = [r for r in rr if r["seed"] == s and r["mark"] == m and r["partner"] == p]
                if x:
                    ms.append(100 * sum(r["success"] for r in x) / sum(r["n"] for r in x))
            if ms:
                seeds.append(_mean(ms))
        out[p] = (_mean(seeds), len(seeds))
    return out


def outcome_mix(rows, arm, task, own: bool, sources=EXAM) -> tuple[dict[str, float], int]:
    """Share of trips per outcome (%), all seeds and late checkpoints pooled. Returns (mix, trips)."""
    x = [
        r for r in rows
        if r["arm"] == arm and r["task"] == task and r["source"] in sources and r["focal"]
        and (r["partner"] == "own") == own
    ]
    n = sum(r["n"] for r in x)
    return {o: 100 * sum(r[o] for r in x) / n for o in OUTCOMES}, n
