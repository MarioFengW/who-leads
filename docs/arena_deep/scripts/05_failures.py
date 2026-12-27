# Run: ~/agent-workbench/worktrees/who-leads/unified-env/.venv/bin/python ~/agent-workbench/scratch/who-leads/orch/arena_deep/scripts/05_failures.py
"""Failures in depth: who hit what and where (collisions), when and after what motion the bar was
torn loose (detach), and what a pair was doing when the time ran out (timeouts).

Writes tables/failures.csv (one row per failed trip), tables/collision_who.csv,
tables/collision_where.csv, tables/early_collisions.csv, tables/timeout_classes.csv,
tables/detach_summary.csv, tables/start_clearance.csv.

Rules of this analysis (stated here, used everywhere):
- Hitter. `end_event` = collision:<x>/<y>, the two touching bodies in alphabetical order; robotN is
  the base at end N of the bar, so the robot that hit is ends[N]. "bar/obstacle_k": the bar itself.
  "arena_k/robotN": an outer wall. 1 collision has a touch as its last event (hitter unknown).
- Obstacle order. Obstacles are ranked by the position of their centre along the straight line from
  start to goal (0 = the first). `ahead_rank` = how many obstacle centres lie between the start and
  the hit obstacle along that line.
- Where the obstacle was relative to the motion: angle between the bar centre's displacement over
  the last second and the direction from the bar centre to the nearest point of the hit obstacle;
  ahead < 60 deg, beside 60-120, behind > 120 (only when the bar centre moved > 5 cm in that second).
- Early collision = time < 6 s (the summary's "first 2 to 6 s").
- Start clearance of a seat = distance from the centre of that robot's base at the start pose to
  the nearest obstacle surface.
- Timeout classes, in this order:
  1 never_left: the bar centre never got more than 1.0 m from the start.
  2 at_goal_unsettled: it ended within 1.0 m of the goal. Sub-classes: parked_outside (the last 5 s
    all outside the 0.25 m radius and the path of the last 5 s < 0.10 m), inside_moving (some of the
    last 5 s inside the radius), creeping_or_circling (the rest).
  3 stalled: path of the last 15 s < 0.5 m (not at the goal). Sub-classes by the distance of the
    bar centre to the nearest obstacle surface: near_obstacle (<= 1.5 m) or in_the_open.
  4 wandering: path of the last 15 s >= 0.5 m but the remaining route distance fell by < 0.5 m.
  5 on_the_way: still gaining ground when the 45 s ended.
- Detach: `detach:robotN` names the wrist over its limit; when both wrists pass the limit in the
  same substep the env lists robot0 then robot1 and the trip keeps the last one, so robot1 is named
  more often than it should be. Sudden change before a detach: turn_end_deg (angle between the
  displacements of the last second and of the second before) and end_speed - pre_speed.
"""
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import lib  # noqa: E402

SC = lib.scenes()
T = lib.load_trips()
XY, OFF = lib.load_paths()
FIELDS = np.load(lib.TAB / "scene_fields_2026.npz")
BY = lib.class_index(T)
task, out = T["task"].astype(str), T["outcome"].astype(str)
e0, e1, g0, g1 = (T[k].astype(str) for k in ("end0", "end1", "g0", "g1"))
eva, evb = T["ev_a"].astype(str), T["ev_b"].astype(str)
n = len(task)


def nearest_point(p, o):
    """Nearest point of obstacle o's surface to point p, and the distance (negative inside)."""
    c = np.asarray(o["center"])
    d = p - c
    if o["type"] == "cylinder":
        r = np.hypot(*d)
        return c + d / max(r, 1e-9) * o["radius"], r - o["radius"]
    yaw = o.get("yaw", 0.0)
    cs, sn = np.cos(yaw), np.sin(yaw)
    lx, ly = cs * d[0] + sn * d[1], -sn * d[0] + cs * d[1]
    hx, hy = o["half"]
    qx, qy = np.clip(lx, -hx, hx), np.clip(ly, -hy, hy)
    q = c + np.array((cs * qx - sn * qy, sn * qx + cs * qy))
    return q, float(np.hypot(*(p - q))) if (abs(lx) > hx or abs(ly) > hy) else -0.0


# ---- scene facts: obstacle order, start clearance of each seat -----------------------------------
scene_rank, start_clear = {}, {}
srow = []
for tk in lib.TASKS:
    for sc in SC[tk]:
        start, u = np.asarray(sc["start"]["bar_center"]), np.asarray(sc["u"])
        al = np.array([(np.asarray(o["center"]) - start) @ u for o in sc["obstacles"]])
        scene_rank[(tk, sc["i"])] = (np.argsort(np.argsort(al)), al)
        cl = []
        for seat in (0, 1):
            rp = np.asarray(sc[f"robot{seat}_start"])
            ds = [lib.shape_dist(rp[None], o)[0] for o in sc["obstacles"]]
            cl.append((float(min(ds)), int(np.argmin(ds))))
        start_clear[(tk, sc["i"])] = cl
        yaw = sc["start"]["bar_yaw"]
        cosang = float(np.array((np.cos(yaw), np.sin(yaw))) @ u)  # +1: robot 1 in front, -1: robot 0 in front
        srow.append({"task": tk, "i": sc["i"], "clear0": round(cl[0][0], 3), "obs0": cl[0][1], "clear1": round(cl[1][0], 3),
                     "obs1": cl[1][1], "bar_vs_trip_cos": round(cosang, 3), "trip_dir_x": round(float(u[0]), 3)})
lib.write_csv(lib.TAB / "start_clearance.csv", srow)

# ---- one row per failed trip ---------------------------------------------------------------------
F = []
fail_idx = np.nonzero(out != "success")[0]
extra = {k: {} for k in ("hit_kind", "hit_seat", "hit_id", "hit_group", "obj", "obj_idx", "to_class", "to_sub")}
for k in fail_idx:
    tk, i = task[k], int(T["i"][k])
    sc = SC[tk][i]
    p = XY[OFF[k]:OFF[k + 1]]
    Tm = float(T["time"][k])
    tt = np.arange(len(p)) * lib.DT
    if int(T["decisions"][k]) % 5:
        tt[-1] = Tm
    row = {"trip": int(k), "task": tk, "i": i, "end0": e0[k], "end1": e1[k], "g0": g0[k], "g1": g1[k],
           "outcome": out[k], "time": Tm, "prog_route_end": round(float(T["prog_route_end"][k]), 4),
           "end_speed": round(float(T["end_speed"][k]), 4), "pre_speed": round(float(T["pre_speed"][k]), 4),
           "turn_end_deg": round(float(T["turn_end_deg"][k]), 2), "touch_count": int(T["touch_count"][k]),
           "hit_kind": "", "hit_seat": -1, "hit_id": "", "hit_group": "", "obj": "", "obj_idx": -1,
           "ahead_rank": -1, "obj_dist_center": "", "obj_rel": "", "in_decision": -1,
           "hit_start_clear": "", "hit_is_closer_at_start": "", "hit_front_at_start": "",
           "to_class": "", "to_sub": ""}
    if out[k] == "collision":
        a, b = eva[k], evb[k]
        if a == "bar":
            row["hit_kind"] = "bar"
            other = b
        elif b.startswith("robot") and not T["end_event"][k].startswith("touch"):
            seat = int(b[-1])
            row.update(hit_kind="robot", hit_seat=seat, hit_id=(e0[k], e1[k])[seat], hit_group=(g0[k], g1[k])[seat])
            other = a
        else:
            row["hit_kind"] = "unknown"
            other = ""
        if other.startswith("obstacle"):
            j = int(other.split("_")[1])
            rank, al = scene_rank[(tk, i)]
            q, dist = nearest_point(p[-1], sc["obstacles"][j])
            row.update(obj="obstacle", obj_idx=j, ahead_rank=int(((al > 0) & (al < al[j])).sum()),
                       obj_dist_center=round(float(dist), 3))
            for dj, mem in enumerate(sc["route"]["decisions"]):
                if j in mem:
                    row["in_decision"] = dj
            # displacement over the last second
            t0 = max(Tm - 1.0, 0.0)
            x0 = np.array((np.interp(t0, tt, p[:, 0]), np.interp(t0, tt, p[:, 1])))
            v = p[-1] - x0
            w = q - p[-1]
            if np.hypot(*v) > 0.05 and np.hypot(*w) > 1e-6:
                ang = np.degrees(np.arccos(np.clip(v @ w / (np.hypot(*v) * np.hypot(*w)), -1, 1)))
                row["obj_rel"] = "ahead" if ang < 60 else ("beside" if ang <= 120 else "behind")
            if row["hit_kind"] == "robot":
                cl = start_clear[(tk, i)]
                seat = row["hit_seat"]
                row["hit_start_clear"] = round(cl[seat][0], 3)
                row["hit_is_closer_at_start"] = int(cl[seat][0] < cl[1 - seat][0])
                yaw = sc["start"]["bar_yaw"]
                cosang = float(np.array((np.cos(yaw), np.sin(yaw))) @ np.asarray(sc["u"]))
                front = 1 if cosang > 0.3 else (0 if cosang < -0.3 else -1)  # -1: bar across the trip
                row["hit_front_at_start"] = "" if front < 0 else int(seat == front)
        elif other.startswith("arena"):
            row.update(obj="arena", obj_idx=int(other.split("_")[1]))
    elif out[k] == "timeout":
        goal = np.asarray(sc["goal"])
        dg = np.hypot(*(p - goal).T)
        sl = np.hypot(*np.diff(p, axis=0).T)
        last5, last15 = tt[1:] > Tm - 5.0 + 1e-9, tt[1:] > Tm - 15.0 + 1e-9
        path5, path15 = float(sl[last5].sum()), float(sl[last15].sum())
        d = lib.bilinear(FIELDS[f"{tk}_{i}_f0"], p)
        k15 = int(np.searchsorted(tt, Tm - 15.0))
        gain15 = float(d[k15] - d[-1])
        if float(T["maxdisp_m"][k]) <= 1.0:
            cls, sub = "never_left", ""
        elif dg[-1] <= 1.0:
            cls = "at_goal_unsettled"
            in5 = dg[tt > Tm - 5.0 + 1e-9]
            sub = "parked_outside" if (in5.min() > 0.25 and path5 < 0.10) else ("inside_moving" if in5.min() <= 0.25 else "creeping_or_circling")
        elif path15 < 0.5:
            cls = "stalled"
            sub = "near_obstacle" if (np.isfinite(T["near_obs_d"][k]) and T["near_obs_d"][k] <= 1.5) else "in_the_open"
        elif gain15 < 0.5:
            cls, sub = "wandering", ""
        else:
            cls, sub = "on_the_way", ""
        row.update(to_class=cls, to_sub=sub)
        row["goal_dist_end"] = round(float(dg[-1]), 3)
        row["path_last5"] = round(path5, 3)
    F.append(row)
fields = list(F[0]) + ["goal_dist_end", "path_last5"]
lib.write_csv(lib.TAB / "failures.csv", [{f: r.get(f, "") for f in fields} for r in F], fields)
FK = {r["trip"]: r for r in F}

# ---- collisions: who hit, per class ---------------------------------------------------------------
rng = np.random.default_rng(2)
who, where, early = [], [], []
for (tk, c), idx in sorted(BY.items()):
    N = len(idx)
    col = [FK[k] for k in idx if out[k] == "collision"]
    if "+" in c:
        d1, d2 = c.split("+")[0], "partner"
    else:
        d1, d2 = c.replace(" own", "").split("-")
    cnt = Counter()
    for r in col:
        if r["hit_kind"] == "robot":
            if "+" in c:
                who_ = d1 if r["hit_group"] == d1 else "partner"
            else:
                who_ = r["hit_group"]
            cnt[(who_, r["obj"])] += 1
        else:
            cnt[(r["hit_kind"], r["obj"])] += 1
    same = d1 == d2
    rob1 = cnt[(d1, "obstacle")] + cnt[(d1, "arena")]
    rob2 = 0 if same else cnt[(d2, "obstacle")] + cnt[(d2, "arena")]
    who.append({"task": tk, "class": c, "trips": N, "collisions": len(col), "first": d1, "second": d2,
                "first_robot_hits": rob1, "second_robot_hits": "" if same else rob2,
                "first_robot_obstacle": cnt[(d1, "obstacle")], "second_robot_obstacle": "" if same else cnt[(d2, "obstacle")],
                "first_robot_wall": cnt[(d1, "arena")], "second_robot_wall": "" if same else cnt[(d2, "arena")],
                "bar_hits": cnt[("bar", "obstacle")] + cnt[("bar", "arena")], "unknown": cnt[("unknown", "")],
                "bar_share": round((cnt[("bar", "obstacle")] + cnt[("bar", "arena")]) / len(col), 4) if col else "",
                "first_share_of_robot_hits": round(rob1 / (rob1 + rob2), 4) if (not same and rob1 + rob2) else "",
                "first_hit_per_trip": round(rob1 / N / (2 if same else 1), 4),  # per robot of that design and trip
                "second_hit_per_trip": "" if same else round(rob2 / N, 4)})
    if col:
        ob = [r for r in col if r["obj"] == "obstacle"]
        rel = Counter(r["obj_rel"] for r in ob)
        tm = np.array([r["time"] for r in col])
        where.append({"task": tk, "class": c, "collisions": len(col),
                      "time_p25": round(float(np.percentile(tm, 25)), 2), "time_p50": round(float(np.median(tm)), 2),
                      "time_p75": round(float(np.percentile(tm, 75)), 2),
                      "share_before_6s": round(float((tm < 6).mean()), 4),
                      "prog_p50": round(float(np.median([r["prog_route_end"] for r in col])), 3),
                      "end_speed_p50": round(float(np.median([r["end_speed"] for r in col])), 3),
                      "share_end_speed_above_0.35": round(float(np.mean([r["end_speed"] > 0.35 for r in col])), 3),
                      "first_obstacle_share": round(float(np.mean([r["ahead_rank"] == 0 for r in ob])), 3) if ob else "",
                      "in_decision_share": round(float(np.mean([r["in_decision"] >= 0 for r in ob])), 3) if ob else "",
                      "ahead": rel["ahead"], "beside": rel["beside"], "behind": rel["behind"],
                      "dist_center_p50": round(float(np.median([r["obj_dist_center"] for r in ob])), 3) if ob else "",
                      "touches_before_mean": round(float(np.mean([r["touch_count"] for r in col])), 3)})
    ec = [r for r in col if r["time"] < 6.0]
    rb = [r for r in ec if r["hit_kind"] == "robot" and r["obj"] == "obstacle"]
    early.append({"task": tk, "class": c, "trips": N, "early_collisions": len(ec), "share_of_trips": round(len(ec) / N, 4),
                  "share_of_collisions": round(len(ec) / len(col), 4) if col else "",
                  "robot_obstacle": len(rb),
                  "hitter_was_closer_at_start": round(float(np.mean([r["hit_is_closer_at_start"] for r in rb])), 3) if rb else "",
                  "hitter_start_clear_p50": round(float(np.median([r["hit_start_clear"] for r in rb])), 3) if rb else "",
                  "hitter_front_at_start": round(float(np.mean([r["hit_front_at_start"] for r in rb if r["hit_front_at_start"] != ""])), 3) if any(r["hit_front_at_start"] != "" for r in rb) else "",
                  "first_obstacle_share": round(float(np.mean([r["ahead_rank"] == 0 for r in rb])), 3) if rb else "",
                  "scenes_with_early": len({r["i"] for r in ec})})
lib.write_csv(lib.TAB / "collision_who.csv", who)
lib.write_csv(lib.TAB / "collision_where.csv", where)
lib.write_csv(lib.TAB / "early_collisions.csv", early)

# ---- timeouts ---------------------------------------------------------------------------------------
tor = []
for (tk, c), idx in sorted(BY.items()):
    to = [FK[k] for k in idx if out[k] == "timeout"]
    cnt = Counter(r["to_class"] for r in to)
    sub = Counter(r["to_sub"] for r in to)
    tor.append({"task": tk, "class": c, "trips": len(idx), "timeouts": len(to),
                **{x: cnt[x] for x in ("never_left", "at_goal_unsettled", "stalled", "wandering", "on_the_way")},
                **{x: sub[x] for x in ("parked_outside", "inside_moving", "creeping_or_circling", "near_obstacle", "in_the_open")},
                "goal_dist_end_p50": round(float(np.median([r["goal_dist_end"] for r in to])), 3) if to else ""})
lib.write_csv(lib.TAB / "timeout_classes.csv", tor)

# ---- detach ----------------------------------------------------------------------------------------
der = []
for (tk, c), idx in sorted(BY.items()):
    de = idx[out[idx] == "detach"]
    if len(de) == 0:
        der.append({"task": tk, "class": c, "trips": len(idx), "detach": 0})
        continue
    tm, ts, ps, tu = T["time"][de], T["end_speed"][de], T["pre_speed"][de], T["turn_end_deg"][de]
    ok = np.isfinite(tu)
    named1 = np.mean([str(T["end_event"][k]) == "detach:robot1" for k in de])
    der.append({"task": tk, "class": c, "trips": len(idx), "detach": len(de),
                "time_p25": round(float(np.percentile(tm, 25)), 2), "time_p50": round(float(np.median(tm)), 2),
                "time_p75": round(float(np.percentile(tm, 75)), 2), "share_before_3s": round(float((tm < 3).mean()), 3),
                "prog_p50": round(float(np.median(T["prog_route_end"][de])), 3),
                "end_speed_p50": round(float(np.median(ts)), 3),
                "speed_change_p50": round(float(np.nanmedian(ts - ps)), 3),
                "turn_p50": round(float(np.median(tu[ok])), 1) if ok.any() else "",
                "turn_above_30_share": round(float((tu[ok] > 30).mean()), 3) if ok.any() else "",
                "near_obstacle_share": round(float(np.mean(T["near_obs_d"][de] <= 1.5)), 3),
                "named_robot1_share": round(float(named1), 3)})
lib.write_csv(lib.TAB / "detach_summary.csv", der)
print("failed trips", len(F))
