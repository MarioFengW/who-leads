# Run: ~/agent-workbench/worktrees/who-leads/unified-env/.venv/bin/python ~/agent-workbench/scratch/who-leads/orch/arena_deep/scripts/23_trace_role.py [STAGE_DIR ...]
"""Trace item 3: the role estimate of group A (Ryan final), by partner, by who starts in front and by outcome.

What the value is: A's role head, a sigmoid of a linear read-out trained against the authority label of the scripted partner
A trained with (0 passive, at most 0.3 assisting, 0.6 to 1 leading). High = A's estimate that the partner decides the direction.
It is a read-out; nothing here shows that A acts on it. Group C's head is constant 0 and is not used.

Reads every stage folder given (default: all stage* folders beside stage1). A partner that is not one of the designs A to D
(a script, a practice or validation robot) is named by its own id; for Ryan's role scripts the script's own authority label is kept too.

One record per A seat of a trip ("seat-trip"; a trip of two A robots gives two). Position of that A robot at the start:
front / rear (bar along the way to the goal, |cos| > 0.3) or across. Per seat-trip: mean over the trip, over the first 2 s,
over 2 to 6 s, over the last 3 s, over rows farther than 1 m from the goal and rows within 1 m.
Outputs: tables/tr_role_seats.csv (one row per seat-trip), tr_role.csv (summary with a scene bootstrap of the mean, 1000 draws,
seed 23 with the group's name, so each group has its own random draws), tr_role_course.csv (mean by second since the start and by second before the end), tr_role_by_partner.csv (per partner run),
tr_role_rows.csv (row-level means by what the bar is doing).
"""
import zlib
from collections import defaultdict

import numpy as np
import tracelib as tl

seats = []
course = defaultdict(lambda: [[] for _ in range(46)])  # (task, partner, position, outcome) -> per second since the start
course_end = defaultdict(lambda: [[] for _ in range(15)])  # per second before the end
rowstat = defaultdict(lambda: [0.0, 0])  # (partner, position, state) -> sum, count


def add_rows(key, vals):
    vals = vals[~np.isnan(vals)]
    if len(vals):
        s = rowstat[key]
        s[0] += float(vals.sum())
        s[1] += len(vals)


STAGES = tl.all_stages()
print("stages:", [str(x) for x in STAGES])
for meta, scenes, trips in tl.cells(STAGES, want=lambda a, b: "A" in (a, b)):
    for trip in trips:
        if "role" not in trip:
            continue
        sc = scenes[trip["i"]]
        g = tl.seat_groups(meta, trip)
        fs, _ = tl.start_front(trip, sc)
        t = trip["t"].astype(float)
        T = float(t[-1])
        own = trip["ends"][0] == trip["ends"][1]
        v = trip["bar_vel"][:, :2].astype(float)
        sp = np.hypot(v[:, 0], v[:, 1])
        gd = trip["goal_dist"].astype(float)
        u = tl.asked_velocity(trip)
        lead = tl.lead_cos(trip)
        for seat in (0, 1):
            if g[seat] != "A":
                continue
            role = trip["role"][:, seat].astype(float)
            if np.isnan(role).all():
                continue
            partner = "A own copy" if own else (g[1 - seat] if g[1 - seat] in "ABCD" else trip["ends"][1 - seat])
            lab = trip["script"][:, 1 - seat, 0].astype(float) if "script" in trip else np.array([np.nan])
            label = float(np.nanmean(lab)) if not np.isnan(lab).all() else float("nan")
            pos = "across" if fs < 0 else ("front" if fs == seat else "rear")
            m = lambda mask: float(np.nanmean(role[mask])) if mask.any() and not np.isnan(role[mask]).all() else float("nan")
            seats.append({
                "task": trip["task"], "a_run": trip["ends"][seat], "partner_run": trip["ends"][1 - seat], "partner": partner, "i": trip["i"], "seat": seat,
                "position": pos, "outcome": trip["outcome"], "time": T, "early_fail": int(trip["outcome"] != "success" and T < tl.EARLY),
                "role_mean": float(np.nanmean(role)), "role_first_2s": m(t <= 2.0), "role_2_to_6s": m((t > 2.0) & (t <= 6.0)), "role_last_3s": m(t > T - 3.0),
                "partner_label_mean": label, "role_far": m(gd > 1.0), "role_within_1m": m(gd <= 1.0), "role_min": float(np.nanmin(role)), "role_max": float(np.nanmax(role)),
            })
            for oc in ("all", trip["outcome"]):
                for task in (trip["task"], "all tasks"):
                    cs, ce = course[(task, partner, pos, oc)], course_end[(task, partner, pos, oc)]
                    sec = np.minimum(np.ceil(t - 1e-9).astype(int), 45)
                    for k in range(1, len(t)):
                        if not np.isnan(role[k]):
                            cs[sec[k]].append(role[k])
                            b = int((T - t[k]) // 1.0)
                            if b < 15:
                                ce[b].append(role[k])
            # row-level: what the bar and the partner are doing
            me_ahead = np.where(np.isnan(lead), np.nan, lead * (1 if seat == 1 else -1))
            pu = np.hypot(u[:, 1 - seat, 0], u[:, 1 - seat, 1])
            for name, mask in (("far, moving >= 0.3 m/s", (gd > 1.0) & (sp >= 0.3)), ("far, slower than 0.3 m/s", (gd > 1.0) & (sp < 0.3)),
                               ("within 1 m of the goal", gd <= 1.0), ("this A robot ahead in the travel", me_ahead > tl.ALONG),
                               ("this A robot behind in the travel", me_ahead < -tl.ALONG), ("partner asks >= 0.8 of the speed cap", pu >= 0.8),
                               ("partner asks < 0.3 of the speed cap", pu < 0.3)):
                add_rows((partner, pos, name), role[mask])
                add_rows((partner, "any", name), role[mask])
tl.write_csv(tl.TAB / "tr_role_seats.csv", seats)


def boot(rr, key):
    """95 % interval of the mean of role_mean, resampling scenes (1000 draws)."""
    by = defaultdict(list)
    for r in rr:
        by[(r["task"], r["i"])].append(r["role_mean"])
    ks = list(by)
    if len(ks) < 5:
        return float("nan"), float("nan")
    sums = np.array([sum(by[k]) for k in ks])
    cnts = np.array([len(by[k]) for k in ks])
    idx = np.random.default_rng([23, zlib.crc32(repr(key).encode())]).integers(0, len(ks), size=(1000, len(ks)))  # own stream per group: adding a stage changes no other group
    means = sums[idx].sum(1) / cnts[idx].sum(1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


G = defaultdict(list)
for r in seats:
    for task in (r["task"], "all tasks"):
        for pos in (r["position"], "any"):
            for oc in ("all", r["outcome"], "early_fail" if r["early_fail"] else "not_early_fail"):
                G[(task, r["partner"], pos, oc)].append(r)
out = []
for (task, partner, pos, oc), rr in sorted(G.items()):
    x = np.array([r["role_mean"] for r in rr])
    lo, hi = boot(rr, (task, partner, pos, oc))
    nm = lambda k: float(np.nanmean([r[k] for r in rr])) if any(not np.isnan(r[k]) for r in rr) else float("nan")
    out.append({"task": task, "partner": partner, "a_position": pos, "outcome": oc, "seat_trips": len(rr), "scenes": len({(r["task"], r["i"]) for r in rr}),
                "role_mean": float(x.mean()), "lo95": lo, "hi95": hi, "sd_between_trips": float(x.std()), "p10": float(np.percentile(x, 10)),
                "p50": float(np.median(x)), "p90": float(np.percentile(x, 90)), "share_above_0.6": float((x > 0.6).mean()), "share_below_0.3": float((x < 0.3).mean()),
                "partner_own_label": nm("partner_label_mean"), "first_2s": nm("role_first_2s"), "s2_to_6": nm("role_2_to_6s"), "last_3s": nm("role_last_3s"), "far_from_goal": nm("role_far"),
                "within_1m": nm("role_within_1m")})
tl.write_csv(tl.TAB / "tr_role.csv", out)

co = []
for (task, partner, pos, oc), cs in sorted(course.items()):
    for sec, vals in enumerate(cs):
        if len(vals) >= 20:
            co.append({"task": task, "partner": partner, "a_position": pos, "outcome": oc, "align": "start", "second": sec, "rows": len(vals), "role_mean": float(np.mean(vals)),
                       "p25": float(np.percentile(vals, 25)), "p50": float(np.median(vals)), "p75": float(np.percentile(vals, 75))})
for (task, partner, pos, oc), ce in sorted(course_end.items()):
    for b, vals in enumerate(ce):
        if len(vals) >= 20:
            co.append({"task": task, "partner": partner, "a_position": pos, "outcome": oc, "align": "end", "second": -b, "rows": len(vals), "role_mean": float(np.mean(vals)),
                       "p25": float(np.percentile(vals, 25)), "p50": float(np.median(vals)), "p75": float(np.percentile(vals, 75))})
tl.write_csv(tl.TAB / "tr_role_course.csv", co)

P = defaultdict(list)
for r in seats:
    P[(r["task"], r["partner"], r["partner_run"], r["position"])].append(r["role_mean"])
    P[(r["task"], r["partner"], r["partner_run"], "any")].append(r["role_mean"])
    P[("all tasks", "A robot " + r["a_run"], "any partner among A B C D", "any")].append(r["role_mean"])
tl.write_csv(tl.TAB / "tr_role_by_partner.csv", [{"task": k[0], "partner": k[1], "partner_run": k[2], "a_position": k[3], "seat_trips": len(v), "role_mean": float(np.mean(v))}
                                                 for k, v in sorted(P.items())])
tl.write_csv(tl.TAB / "tr_role_rows.csv", [{"partner": k[0], "a_position": k[1], "rows_where": k[2], "rows": v[1], "role_mean": v[0] / v[1]} for k, v in sorted(rowstat.items())])

print("A seat-trips:", len(seats))
for r in out:
    if r["outcome"] == "all" and r["a_position"] != "any" and r["task"] == "all tasks":
        print(f"{r['task']:9s} A with {r['partner']:10s} A {r['a_position']:6s} n={r['seat_trips']:5d} mean {r['role_mean']:.3f} [{r['lo95']:.3f}, {r['hi95']:.3f}] p10 {r['p10']:.2f} p90 {r['p90']:.2f} "
              f">0.6: {r['share_above_0.6']:.2f} <0.3: {r['share_below_0.3']:.2f} label {r['partner_own_label']:.2f} | first2 {r['first_2s']:.2f} 2-6 {r['s2_to_6']:.2f} last3 {r['last_3s']:.2f} far {r['far_from_goal']:.2f} near {r['within_1m']:.2f}")
print()
for r in out:
    if r["task"] == "all tasks" and r["a_position"] in ("front", "rear") and r["outcome"] in ("success", "collision", "detach", "timeout") and r["partner"] == "B":
        print(f"A with {r['partner']:10s} A {r['a_position']:6s} {r['outcome']:9s} n={r['seat_trips']:5d} mean {r['role_mean']:.3f} first2 {r['first_2s']:.2f} 2-6 {r['s2_to_6']:.2f} last3 {r['last_3s']:.2f}")
