# Run: ~/agent-workbench/worktrees/who-leads/unified-env/.venv/bin/python ~/agent-workbench/scratch/who-leads/orch/arena_deep/scripts/02_trips.py
"""Read the 861 trip files, check them (results -> tables/checks_02.json), and compute the measures
of every trip from its bar-centre path. Writes tables/trips.csv (one row per trip), tables/trips.npz
(the same columns for the later scripts) and tables/paths.npz (all bar paths, mm, int16).

Sampling: point k is the bar centre at t = 0.2 k s (k = 0 .. decisions // 5); if the trip ended
between two samples the last point is the end instant (t = `time`).

Definitions (all from the bar centre at 5 Hz, positions rounded to 1 mm):
- path_m: sum of the distances between consecutive points.
- straight_m: start to goal. route_m: Ryan's route map, shortest route of the pair with 0.25 m margin
  (RouteMap.start_cost); spec_route_m: the scene generator's own route length (Scene.meta).
- speed of a segment = its length / its duration; segments shorter than 0.1 s (a last partial one) are
  left out of peak and percentiles. still_s: time in segments slower than 0.05 m/s (the env's own
  "stopped" speed). For a success, arrive_s = start of the final unbroken stay within 0.25 m of the
  goal; still_pre_s counts still time before arrive_s only (so the 2 s hold at the goal is not in it).
- remaining route distance d(p) = field 0 of the route map at p (bilinear). back_route_m = sum of the
  increases of d over the trip (moving away from the goal along the route). back_u_m = sum of the
  backward steps along the straight start-goal direction.
- prog_route_end = 1 - d(end) / d(start); prog_route_max = the best value reached.
- end_speed: mean speed over the last 1.0 s; pre_speed: over the second before that; turn_end_deg:
  angle between the displacement of the last second and that of the second before (only if both moved
  more than 2 cm).
- heading_sum_deg: summed absolute change of travel direction between consecutive 0.2 s segments that
  both move faster than 0.05 m/s ("wandering").
"""
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import lib  # noqa: E402

SC = lib.scenes()
FIELDS = np.load(lib.TAB / "scene_fields_2026.npz")
LETTER = lib.entry_letter()
checks = {}

# ---- file hashes against the arena's own SHA256SUMS.txt -------------------------------------------
sums = dict(reversed(line.split()) for line in (lib.ARENA_OUT / "SHA256SUMS.txt").read_text().splitlines())
bad = []
files = sorted(lib.TRIPS.glob("*.jsonl"))
for f in files:
    h = hashlib.sha256(f.read_bytes()).hexdigest()
    key = next((k for k in (f"trips/{f.name}", f.name) if k in sums), None)
    if key is None or sums[key] != h:
        bad.append(f.name)
checks["files"] = len(files)
checks["sha256_mismatch_or_missing"] = len(bad)
checks["sha256_listed"] = len(sums)

cols = defaultdict(list)
xy_all, off = [], [0]
problems = Counter()
end_forms = Counter()
headers = Counter()
per_file_n = Counter()
maxseg = 0.0

for f in files:
    lines = f.read_text().splitlines()
    head = json.loads(lines[0])
    task = head["task"]
    a, b = (e["id"] for e in head["entries"])
    if f.name != f"{task}__{a}__{b}.jsonl":
        problems["name_vs_header"] += 1
    headers[(head["key"], head["commit"], head["scenes_per_task"], head["config_sha256"], head["manifest_sha256"])] += 1
    trips = [json.loads(x) for x in lines[1:]]
    per_file_n[len(trips)] += 1
    if len(trips) != (64 if a == b else 128):
        problems["trip_count"] += 1
    seen = Counter()
    for t in trips:
        e0, e1 = t["ends"]
        if t["task"] != task or {e0, e1} != {a, b}:
            problems["ends_or_task"] += 1
        seen[(e0, e1)] += 1
        sc = SC[task][t["i"]]
        if sc["seed"] != t["seed"]:
            problems["seed"] += 1
        p = np.asarray(t["bar_xy"], float)
        n, dec, T = len(p), t["decisions"], t["time"]
        m = dec // 5
        if n != 1 + m + (dec % 5 != 0):
            problems["n_points"] += 1
        if abs(T - dec * 0.04) > 0.04 + 1e-9:
            problems["time_vs_decisions"] += 1
        start, goal = np.asarray(sc["start"]["bar_center"]), np.asarray(sc["goal"])
        if np.abs(p[0] - start).max() > 0.0011:
            problems["first_point_not_start"] += 1
        out = t["outcome"]
        ev = t["end_event"]
        kind, _, rest = ev.partition(":")
        if kind != out:
            problems["event_vs_outcome"] += 1
        parts = rest.split("/") if rest else []
        form = kind + ":" + "/".join("".join(c if not c.isdigit() else "#" for c in x) for x in parts)
        end_forms[form] += 1
        if out == "timeout" and (abs(T - 45.0) > 1e-6 or dec != 1125):
            problems["timeout_not_45s"] += 1
        if out == "success" and np.hypot(*(p[-1] - goal)) > 0.25 + 0.002:
            problems["success_far_from_goal"] += 1

        # ---- times of the points ------------------------------------------------------------------
        tt = np.arange(n) * lib.DT
        if dec % 5 != 0:
            tt[-1] = T
        seg = np.diff(p, axis=0)
        sl = np.hypot(seg[:, 0], seg[:, 1])
        sd = np.diff(tt)
        ok = sd >= 0.1
        sp = np.where(sd > 0, sl / np.maximum(sd, 1e-9), 0.0)
        maxseg = max(maxseg, float(sp[ok].max()) if ok.any() else 0.0)
        path = float(sl.sum())
        u, r = np.asarray(sc["u"]), np.asarray(sc["r"])
        trip_m = sc["trip_m"]
        f0 = FIELDS[f"{task}_{t['i']}_f0"]
        clear = FIELDS[f"{task}_{t['i']}_clear"]
        d = lib.bilinear(f0, p)
        along = (p - start) @ u
        lat = (p - start) @ r
        dgoal = np.hypot(*(p - goal).T)
        still = float(sd[sp < lib.STILL].sum())
        # arrival for successes: start of the final unbroken stay inside the success radius
        arrive = np.nan
        still_pre = still
        if out == "success":
            inside = dgoal <= 0.25 + 1e-9
            k = n - 1
            while k > 0 and inside[k - 1]:
                k -= 1
            arrive = float(tt[k])
            pre = tt[1:] <= arrive + 1e-9
            still_pre = float(sd[pre & (sp < lib.STILL)].sum())

        def window(t0, t1):
            """Displacement vector and path length between times t0 and t1 (interpolated)."""
            t0, t1 = max(t0, 0.0), max(t1, 0.0)
            x = np.array([np.interp(t0, tt, p[:, 0]), np.interp(t0, tt, p[:, 1])])
            y = np.array([np.interp(t1, tt, p[:, 0]), np.interp(t1, tt, p[:, 1])])
            cum = np.concatenate(([0.0], np.cumsum(sl)))
            return y - x, float(np.interp(t1, tt, cum) - np.interp(t0, tt, cum))

        v1, l1 = window(T - 1.0, T)
        v0, l0 = window(T - 2.0, T - 1.0)
        end_speed = l1 / min(1.0, T) if T > 0 else 0.0
        pre_speed = l0 / 1.0 if T >= 2.0 else np.nan
        turn = np.nan
        if np.hypot(*v1) > 0.02 and np.hypot(*v0) > 0.02 and T >= 2.0:
            cosv = float(v1 @ v0 / (np.hypot(*v1) * np.hypot(*v0)))
            turn = float(np.degrees(np.arccos(np.clip(cosv, -1, 1))))
        _, l15 = window(T - 15.0, T)
        v15, _ = window(T - 15.0, T)
        mv = ok & (sp > lib.STILL)
        hd = np.arctan2(seg[:, 1], seg[:, 0])
        both = mv[1:] & mv[:-1]
        dh = np.abs((np.diff(hd) + np.pi) % (2 * np.pi) - np.pi)
        heading_sum = float(np.degrees(dh[both].sum()))
        # nearest obstacle surface from the bar centre at the end, and which obstacle
        if sc["obstacles"]:
            od = np.array([lib.shape_dist(p[-1:], o)[0] for o in sc["obstacles"]])
            near_obs, near_obs_d = int(od.argmin()), float(od.min())
        else:
            near_obs, near_obs_d = -1, np.nan

        c = cols
        c["file_a"].append(a); c["file_b"].append(b)
        c["task"].append(task); c["end0"].append(e0); c["end1"].append(e1)
        c["g0"].append(LETTER[e0]); c["g1"].append(LETTER[e1])
        c["pairing"].append(lib.pair_label(LETTER[e0], LETTER[e1]))
        c["own_copy"].append(int(a == b))
        c["i"].append(t["i"]); c["outcome"].append(out); c["time"].append(T)
        c["decisions"].append(dec); c["touch_count"].append(t["touch_count"])
        c["contact_time"].append(t["contact_time"]); c["end_event"].append(ev)
        c["ev_a"].append(parts[0] if parts else ""); c["ev_b"].append(parts[1] if len(parts) > 1 else "")
        c["n_pts"].append(n)
        c["straight_m"].append(trip_m); c["route_m"].append(sc["route"]["start_cost"])
        c["spec_route_m"].append((sc.get("meta") or {}).get("geodesic_len_m", np.nan))
        c["n_dec"].append(sc["route"]["n_decisions"])
        c["path_m"].append(path)
        c["mean_speed"].append(path / T if T > 0 else 0.0)
        c["peak_speed"].append(float(sp[ok].max()) if ok.any() else 0.0)
        c["p50_speed"].append(float(np.median(sp[ok])) if ok.any() else 0.0)
        c["still_s"].append(still); c["still_pre_s"].append(still_pre); c["arrive_s"].append(arrive)
        c["back_route_m"].append(float(np.maximum(np.diff(d), 0).sum()))
        c["back_u_m"].append(float(np.maximum(-np.diff(along), 0).sum()))
        c["d_start"].append(float(d[0])); c["d_end"].append(float(d[-1])); c["d_min"].append(float(d.min()))
        c["prog_route_end"].append(float(1 - d[-1] / d[0])); c["prog_route_max"].append(float(1 - d.min() / d[0]))
        c["prog_u_end"].append(float(along[-1] / trip_m)); c["prog_u_max"].append(float(along.max() / trip_m))
        c["goal_dist_end"].append(float(dgoal[-1])); c["goal_dist_min"].append(float(dgoal.min()))
        c["lat_absmax"].append(float(np.abs(lat).max())); c["lat_end"].append(float(lat[-1]))
        c["along_end"].append(float(along[-1]))
        c["maxdisp_m"].append(float(np.hypot(*(p - p[0]).T).max()))
        c["end_speed"].append(end_speed); c["pre_speed"].append(pre_speed); c["turn_end_deg"].append(turn)
        c["path_last15"].append(l15); c["disp_last15"].append(float(np.hypot(*v15)))
        c["heading_sum_deg"].append(heading_sum)
        c["clear_end"].append(float(lib.bilinear(clear, p[-1:])[0]))
        c["near_obs"].append(near_obs); c["near_obs_d"].append(near_obs_d)
        c["x_end"].append(float(p[-1, 0])); c["y_end"].append(float(p[-1, 1]))
        xy_all.append(np.rint(p * 1000).astype(np.int16))
        off.append(off[-1] + n)
    if a == b:
        if seen != Counter({(a, a): 64}):
            problems["seat_orders"] += 1
    elif seen != Counter({(a, b): 64, (b, a): 64}):
        problems["seat_orders"] += 1

n_trips = len(cols["task"])
checks.update(
    trips=n_trips, trips_per_file=dict(per_file_n), headers_distinct=len(headers),
    header=[str(x) for x in next(iter(headers))], problems=dict(problems),
    end_event_forms=dict(end_forms.most_common()),
    outcomes=dict(Counter(cols["outcome"])), max_segment_speed=round(maxseg, 4),
)

# ---- recount against arena.csv (every line, every outcome) -----------------------------------------
mine = defaultdict(Counter)
for task, e0, e1, a, b, out in zip(cols["task"], cols["end0"], cols["end1"], cols["file_a"], cols["file_b"], cols["outcome"], strict=True):
    if e0 == e1:
        mine[(task, e0, e1, "both")][out] += 1
    else:
        mine[(task, e0, e1, "0")][out] += 1  # e0 is the row, seated at end 0
        mine[(task, e1, e0, "1")][out] += 1  # e1 is the row, seated at end 1
ref = lib.read_csv(lib.ARENA_OUT / "arena.csv")
poster_same = (lib.POSTER / "arena.csv").read_bytes() == (lib.ARENA_OUT / "arena.csv").read_bytes()
diff, matched = 0, 0
for row in ref:
    k = (row["task"], row["row_id"], row["col_id"], row["row_seat"])
    got = mine.get(k, Counter())
    same = all(int(row[o]) == got.get(o, 0) for o in ("success", "detach", "drop", "collision", "timeout")) and int(row["n"]) == sum(got.values())
    matched += same
    diff += not same
checks["arena_csv_lines"] = len(ref)
checks["arena_csv_lines_equal_to_recount"] = matched
checks["arena_csv_lines_different"] = diff
checks["arena_csv_poster_copy_identical"] = poster_same
(lib.TAB / "checks_02.json").write_text(json.dumps(checks, indent=1))
print(json.dumps(checks, indent=1))

# ---- write ------------------------------------------------------------------------------------------
arr = {}
for k, v in cols.items():
    arr[k] = np.asarray(v)
np.savez_compressed(lib.TAB / "trips.npz", **arr)
np.savez_compressed(lib.TAB / "paths.npz", xy_mm=np.concatenate(xy_all), off=np.asarray(off, np.int64))
names = list(cols)
with open(lib.TAB / "trips.csv", "w") as f:
    f.write("trip," + ",".join(names) + "\n")
    for k in range(n_trips):
        vals = []
        for nme in names:
            v = cols[nme][k]
            vals.append(("%.4f" % v) if isinstance(v, float) else str(v))
        f.write(f"{k}," + ",".join(vals) + "\n")
print("trips", n_trips)
