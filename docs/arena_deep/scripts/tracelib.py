# Shared helpers for the trace scripts 21-29 (no run command: imported by them).
"""Reads the role-trace cells (one .npz per cell, written by experiments/arena/role_trace.py) with numpy only.

The stage folder is the first command-line argument of each trace script, or the default STAGE below.
Nothing here needs my other tables: the front end, the pair class and the obstacle geometry are all
computed from what the .npz itself stores, so every trace script can be run again on a stage folder.

Frames (from the env's docstring): robot 0 holds the bar's minus end; bar yaw = direction minus -> plus end.
A seat's action is (vx, vy, turn) in its own bar frame: x along the bar toward the partner, y to its left;
(vx, vy) * 0.5 m/s is the bar velocity it asks for, turn * yaw_rate_cap the bar yaw rate (counter-clockwise).
"""
import json
import math
import sys
from pathlib import Path

import numpy as np

STAGE = Path.home() / "agent-workbench/scratch/who-leads/orch/role_trace_2026/stage1"
ROOT = Path.home() / "agent-workbench/scratch/who-leads/orch/arena_deep"
TAB = ROOT / "tables"
TASKS = ("T1", "T4", "T8")
ALONG = 0.3  # |cos| above which the bar counts as pointing along a direction (same rule as 06_front_rear.py)
MOVING = 0.10  # m/s: rows slower than this have no direction of travel
EARLY = 6.0  # s: a trip that fails before this is an "early failure"
FIELDS = ("t", "bar", "bar_vel", "robot_pose", "robot_vel", "action", "action_mean", "force", "wrench_norm", "wrench_peak", "goal_dist", "contact",
          "role", "guess", "script")


def stage_dir():
    args = [a for a in sys.argv[1:] if not a.startswith("-")]
    return Path(args[0]) if args else STAGE


def all_stages():
    """The stage folders named on the command line, or every stage* folder beside the default one."""
    args = [Path(a) for a in sys.argv[1:] if not a.startswith("-")]
    return args or sorted(STAGE.parent.glob("stage*"))


def cells(stage=None, tasks=TASKS, want=None):
    """Yield (meta, scenes, trips) per cell; a trip is its line plus one array per field. want(g0, g1) filters by the first letter of
    each end's group (A, B, C, D; R = a script of Ryan, L = a script or a practice or validation robot of Lucas). stage: one folder or a list."""
    stages = [stage_dir()] if stage is None else ([stage] if isinstance(stage, (str, Path)) else list(stage))
    for path in sorted(q for st in stages for q in Path(st).glob("*.npz")):
        if path.name.split("__")[0] not in tasks:
            continue
        with np.load(path) as z:
            meta = json.loads(str(z["meta"]))
            g = [e["group"][0] for e in meta["header"]["entries"]]
            if want is not None and not want(g[0], g[1]):
                continue
            off = z["offsets"]
            scenes = {int(i): json.loads(s) for i, s in zip(z["scene_i"], z["scenes"], strict=True)}
            arr = {k: z[k] for k in FIELDS if k in z.files}
            lines = [json.loads(s) for s in z["trips"]]
        meta["groups"] = g
        meta["ids"] = [e["id"] for e in meta["header"]["entries"]]
        trips = [line | {k: v[a:b] for k, v in arr.items()} for line, a, b in zip(lines, off[:-1], off[1:], strict=True)]
        yield meta, scenes, trips


def seat_groups(meta, trip):
    """Design letter of the robot at end 0 and at end 1 of this trip."""
    letter = dict(zip(meta["ids"], meta["groups"], strict=True))
    return letter[trip["ends"][0]], letter[trip["ends"][1]]


def start_front(trip, scene):
    """(seat that starts at the front end or -1 if the bar starts across, cosine). Front = the end nearer the goal along the bar."""
    r0, r1 = trip["robot_pose"][0, 0, :2].astype(float), trip["robot_pose"][0, 1, :2].astype(float)
    c = trip["bar"][0, :2].astype(float)
    g = np.asarray(scene["goal"], float) - c
    a = r1 - r0
    cos = float(a @ g / (np.hypot(*a) * np.hypot(*g)))
    return (1 if cos > ALONG else 0 if cos < -ALONG else -1), cos


def lead_cos(trip):
    """Per row: cosine between the bar axis (end 0 -> end 1) and the bar centre's velocity; NaN when slower than MOVING.
    +1: end 1 is ahead in the direction of travel, -1: end 0 is ahead."""
    a = (trip["robot_pose"][:, 1, :2] - trip["robot_pose"][:, 0, :2]).astype(float)
    a /= np.hypot(a[:, 0], a[:, 1])[:, None]
    v = trip["bar_vel"][:, :2].astype(float)
    sp = np.hypot(v[:, 0], v[:, 1])
    out = np.full(len(sp), np.nan)
    m = sp >= MOVING
    out[m] = (a[m] * v[m]).sum(1) / sp[m]
    return out


def asked_velocity(trip):
    """(rows, 2 seats, 2): the bar velocity each seat asks for, world axes, as a fraction of the speed cap (action clipped to [-1, 1])."""
    yaw = trip["bar"][:, 2].astype(float)
    act = np.clip(trip["action_mean"].astype(float), -1, 1)
    out = np.full((len(yaw), 2, 2), np.nan)
    for i in range(2):
        th = yaw + (math.pi if i == 1 else 0.0)
        c, s = np.cos(th), np.sin(th)
        out[:, i, 0] = act[:, i, 0] * c - act[:, i, 1] * s
        out[:, i, 1] = act[:, i, 0] * s + act[:, i, 1] * c
    return out


def obstacle_gap(p, o):
    """Distance from the points p (n, 2) to the surface of obstacle o (negative inside), and the nearest surface point."""
    p = np.atleast_2d(np.asarray(p, float))
    c = np.asarray(o["center"], float)
    if o["type"] == "cylinder":
        d = p - c
        r = np.hypot(d[:, 0], d[:, 1])
        return r - o["radius"], c + d / np.maximum(r, 1e-9)[:, None] * o["radius"]
    yaw = o.get("yaw", 0.0)
    cy, sy = math.cos(yaw), math.sin(yaw)
    d = p - c
    loc = np.stack([d[:, 0] * cy + d[:, 1] * sy, -d[:, 0] * sy + d[:, 1] * cy], 1)
    h = np.asarray(o["half"], float)
    q = np.clip(loc, -h, h)
    out = loc - q
    dist = np.hypot(out[:, 0], out[:, 1])
    inside = dist == 0
    dist[inside] = -np.min(h - np.abs(loc[inside]), 1) if inside.any() else dist[inside]
    near = np.stack([c[0] + q[:, 0] * cy - q[:, 1] * sy, c[1] + q[:, 0] * sy + q[:, 1] * cy], 1)
    return dist, near


def hit(trip):
    """For a collision: (seat that hit or -1 for the bar or unknown, obstacle index or -1 for a wall/other)."""
    ev = trip.get("end_event") or ""
    if not ev.startswith("collision:"):
        return -1, -1
    a, _, b = ev.split(":", 1)[1].partition("/")
    seat = 0 if "robot0" in (a, b) else 1 if "robot1" in (a, b) else -1
    obs = next((int(x.split("_")[1]) for x in (a, b) if x.startswith("obstacle_")), -1)
    return seat, obs


def pair_label(g0, g1):
    """Design pair in a fixed order, and which seat holds the first design (for A with A etc.: seat 0)."""
    order = "ABCD"
    if order.index(g0) <= order.index(g1):
        return f"{g0}-{g1}", 0
    return f"{g1}-{g0}", 1


def write_csv(path, rows, cols=None):
    import csv
    cols = cols or list(rows[0].keys())
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in r.items()})


# The measures of 22_trace_precollision.py (same code), for the scripts after it.
def rel_measures(trip, front, obstacle, rows):
    """Mean of each measure over the given rows (those where the bar moves), relative to the obstacle; None if no such row."""
    rows = np.asarray([k for k in rows if k >= 1], int)
    if not len(rows):
        return None
    rear = 1 - front
    c = trip["bar"][rows, :2].astype(float)
    v = trip["bar_vel"][rows, :2].astype(float)
    sp = np.hypot(v[:, 0], v[:, 1])
    ok = sp >= MOVING
    if not ok.any():
        return None
    rows, c, v, sp = rows[ok], c[ok], v[ok], sp[ok]
    vh = v / sp[:, None]
    pf = trip["robot_pose"][rows, front, :2].astype(float)
    gap, near = obstacle_gap(pf, obstacle)
    o = near - pf
    o /= np.maximum(np.hypot(o[:, 0], o[:, 1]), 1e-9)[:, None]
    n = np.stack([-vh[:, 1], vh[:, 0]], 1)
    n *= np.where((n * o).sum(1) > 0, -1.0, 1.0)[:, None]
    u = asked_velocity(trip)[rows]
    turn = np.clip(trip["action_mean"][rows, :, 2].astype(float), -1, 1)
    lever = pf - c
    swing = np.sign((np.stack([-lever[:, 1], lever[:, 0]], 1) * n).sum(1))  # +1: a counter-clockwise turn moves the front end away
    f = trip["force"][rows, :, :2].astype(float)
    uf, ur = u[:, front], u[:, rear]
    nf, nr = np.hypot(uf[:, 0], uf[:, 1]), np.hypot(ur[:, 0], ur[:, 1])
    cosa = (uf * ur).sum(1) / np.maximum(nf * nr, 1e-9)
    vals = {
        "gap": gap, "bar_speed": sp, "front_closing_speed": (trip["robot_vel"][rows, front, :2].astype(float) * o).sum(1),
        "front_asked_speed": nf, "rear_asked_speed": nr, "front_fwd": (uf * vh).sum(1), "rear_fwd": (ur * vh).sum(1),
        "front_away": (uf * n).sum(1), "rear_away": (ur * n).sum(1), "front_turn_away": turn[:, front] * swing, "rear_turn_away": turn[:, rear] * swing,
        "cos_asked": cosa, "front_f_along": (f[:, front] * vh).sum(1), "rear_f_along": (f[:, rear] * vh).sum(1),
        "front_f_away": (f[:, front] * n).sum(1), "rear_f_away": (f[:, rear] * n).sum(1),
        "bar_yaw_rate_away": trip["bar_vel"][rows, 2].astype(float) * swing,
    }
    return {k: float(np.mean(x)) for k, x in vals.items()}


def rows_between(t, a, b):
    return np.flatnonzero((t > a + 1e-9) & (t <= b + 1e-9))
