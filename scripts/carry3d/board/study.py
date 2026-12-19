"""Study data: one entry per arm (all seeds together), success by partner type, trend, progress
and the stranger-test bar. Pure; collect.py puts study_data(...) into board.json as "study" and the
board app draws it at /study.

An arm is a run id without its seed suffix: V3_AD3_M1_s1 and V3_AD3_M1_s2 are arm V3_AD3_M1;
a continuation V3_AD_m5_s1c is arm "V3_AD_m5 (cont)". Plain-word labels, groups, baselines and
step offsets come from studies.json next to this file; arms not listed there go to "Other".
"""

from __future__ import annotations

import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
CATS = ("all", "self", "self~m", "pool", "easy", "firm", "mild", "changer", "wrong")
WINDOW_M = 2  # "now" = the last 2M steps
TREND_GAP_M = 6  # trend = now vs the 2M window 6M earlier
MIN_TRIPS = 10  # fewer trips in a window: no number
_SEED = re.compile(r"^(.*)_s(\d+)(c?)$")


def category(key: str) -> str:
    """outcomes.jsonl by_kind key -> partner category. 'T1' self, 'T1~m' mirrored self,
    'T1@s11' / 'T1@s11~m' pool robot, 'T1@s:easy' scripted style. (probe.py inlines the same.)"""
    if "@s:" in key:
        return key.split("@s:", 1)[1].removesuffix("~m")
    if "@" in key:
        return "pool"
    return "self~m" if key.endswith("~m") else "self"


def arm_of(run_id: str) -> tuple[str, str] | None:
    """(arm, seed label) or None when the id has no seed suffix."""
    m = _SEED.match(run_id)
    if not m:
        return None
    return (m.group(1) + (" (cont)" if m.group(3) else ""), "s" + m.group(2))


def window(by_cat: list, lo: float, hi: float) -> dict:
    """{cat: (episodes, successes)} summed over million bins lo <= M < hi; 'all' sums every cat."""
    out = {c: [0, 0] for c in CATS}
    for m, cats in by_cat:
        if lo <= m < hi:
            for c, (n, s) in cats.items():
                if c in out:
                    out[c][0] += n
                    out[c][1] += s
                out["all"][0] += n
                out["all"][1] += s
    return {c: tuple(v) for c, v in out.items()}


def rate(ns) -> float | None:
    n, s = ns
    return s / n if n >= MIN_TRIPS else None


def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def seed_summary(by_cat: list) -> dict:
    last = max((m for m, _ in by_cat), default=None)
    if last is None:
        return {"now": {}, "trend": None}
    now = window(by_cat, last + 1 - WINDOW_M, last + 1)
    then = window(by_cat, last + 1 - WINDOW_M - TREND_GAP_M, last + 1 - TREND_GAP_M)
    a, b = rate(now["all"]), rate(then["all"])
    early = last + 1 - TREND_GAP_M < WINDOW_M
    return {"now": {c: rate(v) for c, v in now.items()},
            "trend": None if (a is None or b is None or early) else a - b}


def curves(by_cat: list, offset_m: float) -> dict:
    """{cat: [[M at bin centre, success], ...]} in 2M bins."""
    if not by_cat:
        return {}
    last = int(max(m for m, _ in by_cat))
    out = {c: [] for c in CATS}
    for lo in range(0, last + 1, 2):
        w = window(by_cat, lo, lo + 2)
        for c in CATS:
            r = rate(w[c])
            if r is not None:
                out[c].append([lo + 1 + offset_m, round(r, 4)])
    return out


def mean_curve(seed_curves: list) -> list:
    xs = sorted({x for p in seed_curves for x, _ in p})
    out = []
    for x in xs:
        y = mean([dict((a, b) for a, b in p).get(x) for p in seed_curves])
        if y is not None:
            out.append([x, round(y, 4)])
    return out


def verdict(now_all: float | None, trend: float | None) -> str:
    if now_all is None:
        return "waiting"
    if now_all < 0.05 and trend is not None and trend < -0.10:
        return "collapsed"
    if trend is None:
        return "too early"
    if trend >= 0.05:
        return "rising"
    if trend <= -0.05:
        return "falling"
    return "flat"


def bar_check(now: dict, bar: dict, seed_nows: list, expected: int = 2) -> dict:
    """{'passed': True/False/None, 'short': [cat, ...]} on the seed mean; None until the arm has
    its expected number of seeds and every seed has a number for every bar category (a missing
    or empty seed must not let the others pass alone)."""
    if (not bar or len(seed_nows) < expected
            or any(sn.get(c) is None for sn in seed_nows for c in bar)):
        return {"passed": None, "short": []}
    short = [c for c, need in bar.items() if now[c] < need]
    return {"passed": not short, "short": short}


def study_data(runs: list, studies: dict) -> dict:
    known = {a["arm"]: (g["title"], a) for g in studies.get("groups", []) for a in g.get("arms", [])}
    prefixes = tuple(studies.get("prefixes", []))
    bar = studies.get("bar", {})
    found: dict = {}
    for r in runs:
        rid = str(r.get("id") or "")
        got = arm_of(rid)
        if not got or not prefixes or not rid.startswith(prefixes) or r.get("kind") == "eval":
            continue
        found.setdefault(got[0], []).append((got[1], r))
    arms = {}
    for name, seeds in found.items():
        seeds.sort(key=lambda x: int(x[0][1:]))
        group, spec = known.get(name, ("Other", {}))
        off = spec.get("offset_m", 0)
        sums = [seed_summary(r.get("by_cat") or []) for _, r in seeds]
        now = {c: mean([s["now"].get(c) for s in sums]) for c in CATS}
        trend = mean([s["trend"] for s in sums])
        seed_curves = [curves(r.get("by_cat") or [], off) for _, r in seeds]
        statuses = [r["status"] for _, r in seeds]
        arms[name] = {
            "arm": name, "group": group, "label": spec.get("label") or first_clause(
                (seeds[0][1].get("note") or {}).get("title")),
            "base": spec.get("base"),
            "status": ("running" if "running" in statuses else "planned" if "planned" in statuses
                       else "stopped" if all(s == "stopped" for s in statuses) else "ended"),
            "verdict": verdict(now["all"], trend), "trend": trend, "now": now,
            "bar": bar_check(now, bar, [x["now"] for x in sums], spec.get("seeds", 2)),
            "seeds": [{"seed": s, "id": r.get("id"), "host": r.get("host"), "status": r["status"],
                       "steps_m": None if r.get("steps") is None else r["steps"] / 1e6 + off,
                       "budget_m": None if not r.get("budget") else r["budget"] / 1e6 + off,
                       "eta": r.get("eta"), "now": x["now"]}
                      for (s, r), x in zip(seeds, sums)],
            "curve": {c: mean_curve([sc.get(c, []) for sc in seed_curves]) for c in CATS},
            "seed_curves": {c: [sc.get(c, []) for sc in seed_curves] for c in CATS},
        }
    groups = []
    for g in studies.get("groups", []):
        names = [a["arm"] for a in g.get("arms", []) if a["arm"] in arms]
        if names:
            groups.append({"title": g["title"], "arms": names})
    other = sorted(n for n, a in arms.items() if a["group"] == "Other")
    for n in other:  # unlisted arms: no curves, to keep board.json small
        arms[n].pop("seed_curves")
        arms[n]["curve"] = {}
    return {"cats": list(CATS), "bar": bar, "window_m": WINDOW_M, "trend_gap_m": TREND_GAP_M,
            "groups": groups, "other": other, "arms": arms}


def first_clause(t: str | None) -> str:
    if not t:
        return ""
    return re.split(r"[.;:(]", t, maxsplit=1)[0][:110]


def load_studies() -> dict:
    p = HERE / "studies.json"
    return json.loads(p.read_text()) if p.exists() else {"prefixes": [], "groups": []}
