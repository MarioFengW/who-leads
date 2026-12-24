"""Read results/raw and write the tables that PLAN.md asks for."""

# ruff: noqa: E501  (the long lines are table rows)

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run as r  # noqa: E402
import stats  # noqa: E402

CONDS = ("intact", "mean_both", "swap_both", "swap_lucas", "swap_ryan")


def load() -> list[dict]:
    rows = []
    for p in sorted(r.RAW.glob("*.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        seat = 0 if d["a"].startswith("lucas") else 1
        lucas, ryan = (d["a"], d["b"]) if seat == 0 else (d["b"], d["a"])
        for cond, trips in d["trips"].items():
            rows += [
                {
                    **t,
                    "kind": d["kind"],
                    "task": d["task"],
                    "cond": cond,
                    "a": d["a"],
                    "b": d["b"],
                    "lucas": lucas.split(":")[1],
                    "ryan": ryan.split(":")[1],
                    "lucas_seat": seat,
                }
                for t in trips
            ]
    return rows


def pct(x: tuple[float, float, float]) -> str:
    return f"{100 * x[0]:.1f} [{100 * x[1]:.1f}, {100 * x[2]:.1f}]"


def counts(rows: list[dict]) -> str:
    c = Counter(x["outcome"] for x in rows)
    return ", ".join(f"{k} {100 * v / len(rows):.0f}%" for k, v in c.most_common())


def e1(rows: list[dict]) -> list[str]:
    rows = [x for x in rows if x["kind"] == "touch"]
    cells = {c: stats.grid([x for x in rows if x["cond"] == c], r.N) for c in CONDS}
    out = [
        "## E1. Felt force (T1)",
        "",
        "| Condition | Trips | Success % | Minus intact | Outcomes | Same side as intact |",
        "|---|---:|---:|---:|---|---:|",
    ]
    side = {(x["a"], x["b"], x["scene"]): x["side"] for x in rows if x["cond"] == "intact"}
    for c in CONDS:
        sub = [x for x in rows if x["cond"] == c]
        both = [(x["side"], side[x["a"], x["b"], x["scene"]]) for x in sub]
        both = [p for p in both if None not in p]
        same = 100 * np.mean([p == q for p, q in both])
        diff = "" if c == "intact" else pct(stats.interval(cells[c] - cells["intact"]))
        out.append(
            f"| {c} | {len(sub)} | {pct(stats.interval(cells[c]))} | {diff} | {counts(sub)} | {same:.0f}% |"
        )
    d = stats.interval(cells["swap_both"] - cells["intact"])
    verdict = (
        "needed"
        if d[0] <= -0.20 and d[2] < 0
        else "not needed"
        if d[1] >= -0.10 and d[2] <= 0.10
        else "inconclusive"
    )
    out += ["", f"Verdict by the rule: **{verdict}**.", "", "By Lucas policy (success %):", ""]
    for lucas in r.ADAPTIVE_LUCAS:
        vals = [
            f"{c} {100 * np.mean([x['success'] for x in rows if x['cond'] == c and x['lucas'] == lucas]):.0f}"
            for c in CONDS
        ]
        out.append(f"- {lucas}: " + ", ".join(vals))
    return out


def e2(rows: list[dict]) -> list[str]:
    rows = [
        x
        for x in rows
        if x["kind"] in ("pair", "touch") and x["cond"] == "intact" and x["scene"] < r.N
    ]
    out = [
        "## E2. New scenes, seeds and tasks",
        "",
        "| Task | Group | Trips | Success % | Outcomes |",
        "|---|---|---:|---:|---|",
    ]
    groups = [("both adaptive", r.ADAPTIVE_LUCAS, r.P3S + r.S2IB)]
    groups += [
        (f"{a[3:-3]} x {fam}", (a,), seeds)
        for a in r.ADAPTIVE_LUCAS
        for fam, seeds in (("P3S", r.P3S), ("S2IB", r.S2IB), ("rigid", r.RIGID))
    ]
    groups += [
        ("plain x adaptive", (r.PLAIN,), r.FIRST_SEEDS),
        ("plain x rigid", (r.PLAIN,), r.RIGID),
    ]
    verdicts = []
    for task in ("T1", "T4", "T8"):
        for label, lucas, ryan in groups:
            sub = [
                x for x in rows if x["task"] == task and x["lucas"] in lucas and x["ryan"] in ryan
            ]
            ci = stats.interval(stats.grid(sub, r.N))
            out.append(f"| {task} | {label} | {len(sub)} | {pct(ci)} | {counts(sub)} |")
            if label == "both adaptive":
                verdicts.append(f"{task}: **{'holds' if ci[1] >= 0.80 else 'does not hold'}**")
    out += [
        "",
        "Claim (lower end at least 80%): " + "; ".join(verdicts) + ".",
        "",
        "T1 success by Ryan seed, both Lucas policies (%): "
        + ", ".join(
            f"{s} {100 * np.mean([x['success'] for x in rows if x['task'] == 'T1' and x['ryan'] == s and x['lucas'] in r.ADAPTIVE_LUCAS]):.0f}"
            for s in r.P3S + r.S2IB
        ),
    ]
    return out


def e3(rows: list[dict]) -> list[str]:
    natural = {}
    for x in rows:
        if x["kind"] == "natural":
            seat = 0 if x["b"].startswith("scripted") else 1
            natural[(x["a"], x["b"])[seat].split(":")[1], seat, x["scene"]] = x["side"]
    trips, dropped = [], Counter()
    for x in rows:
        if (
            x["kind"] != "pair"
            or x["task"] != "T1"
            or x["ryan"] not in r.RIGID
            or x["lucas"] == r.PLAIN
        ):
            continue
        mine = natural[x["lucas"], x["lucas_seat"], x["scene"]]
        other = natural[x["ryan"], 1 - x["lucas_seat"], x["scene"]]
        if None in (mine, other):
            dropped[x["lucas"]] += 1
            continue
        trips.append({**x, "conflict": mine != other, "rigid_side": other})

    def rate(sub: list[dict], lucas: str, conflict: bool) -> float:
        v = [t["success"] for t in sub if t["lucas"] == lucas and t["conflict"] == conflict]
        return float(np.mean(v)) if v else float("nan")

    def gap(sub: list[dict], conflict: bool) -> float:
        return rate(sub, "LG_G2_s1", conflict) - rate(sub, "LG_W4c_s1", conflict)

    out = [
        "## E3. Rigid partner (T1, 96 scenes)",
        "",
        "| Robot | Scenes | Trips | Success % | To the rigid side | Opposed, first 4 s | Outcomes |",
        "|---|---|---:|---:|---:|---:|---|",
    ]
    for lucas in r.ADAPTIVE_LUCAS:
        for conflict in (False, True):
            sub = [t for t in trips if t["lucas"] == lucas and t["conflict"] == conflict]
            ci = stats.scene_interval(sub, lambda s: float(np.mean([t["success"] for t in s])))
            passed = [t["side"] == t["rigid_side"] for t in sub if t["side"] is not None]
            out.append(
                f"| {lucas} | {'conflict' if conflict else 'no conflict'} | {len(sub)} | {pct(ci)} | "
                f"{100 * np.mean(passed):.0f}% of {len(passed)} | "
                f"{100 * np.mean([t['oppose_share'] for t in sub]):.0f}% | {counts(sub)} |"
            )
    dd = stats.scene_interval(trips, lambda s: gap(s, True) - gap(s, False))
    out += [
        "",
        f"G2 minus W4c: no conflict {pct(stats.scene_interval(trips, lambda s: gap(s, False)))}, "
        f"conflict {pct(stats.scene_interval(trips, lambda s: gap(s, True)))}; "
        f"difference of gaps {pct(dd)}.",
        "",
        f"Verdict by the rule: yielding explanation **{'supported' if dd[1] > 0 else 'not supported'}**.",
        "",
        f"Trips left out (no side for one robot): {dict(dropped)}.",
        "",
        "Median time of failure (s): "
        + ", ".join(
            f"{a} {np.median([t['time'] for t in trips if t['lucas'] == a and not t['success']]):.1f}"
            for a in r.ADAPTIVE_LUCAS
        ),
    ]
    return out


def main() -> None:
    rows = load()
    text = "\n".join(
        [
            "# Cross-team follow-up results",
            "",
            "Rules: `PLAN.md`. Scene key 42. Rates are percentages with 95% intervals.",
            "",
            *e1(rows),
            "",
            *e2(rows),
            "",
            *e3(rows),
            "",
        ]
    )
    (HERE / "results" / "report.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
