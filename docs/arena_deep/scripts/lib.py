# Shared helpers (no run command: imported by the numbered scripts).
"""Paths, names and small numpy helpers shared by the numbered scripts. numpy only."""
import csv
import json
from pathlib import Path

import numpy as np

HOME = Path.home()
ROOT = HOME / "agent-workbench/scratch/who-leads/orch/arena_deep"
TRIPS = HOME / "agent-workbench/scratch/who-leads/orch/arena_out_2026/trips"
ARENA_OUT = HOME / "agent-workbench/scratch/who-leads/orch/arena_out_2026"
POSTER = HOME / "agent-workbench/worktrees/who-leads/final/poster/data/arena"
TAB, FIG = ROOT / "tables", ROOT / "figs"
TASKS = ("T1", "T4", "T8")
DT = 0.2  # s between recorded bar points
STILL = 0.05  # m/s: the env's own "stopped" speed (Params.success_speed, 10 % of the 0.5 m/s cap)

GROUP_LETTER = {
    "A Ryan final": "A", "B Lucas final": "B", "C Ryan only-led": "C", "D Lucas self-play": "D",
    "Ryan script": "RS", "Lucas script": "LS", "Lucas practice robot": "LP",
    "Lucas held-out robot": "LH",
}
DESIGNS = ("A", "B", "C", "D")
# colour-blind-safe (Okabe-Ito)
OUTCOME_COLOR = {"success": "#009E73", "collision": "#D55E00", "detach": "#CC79A7",
                 "timeout": "#0072B2", "drop": "#000000"}
DESIGN_COLOR = {"A": "#0072B2", "B": "#E69F00", "C": "#56B4E9", "D": "#CC79A7"}
OKABE = ["#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7", "#56B4E9", "#F0E442", "#000000"]


def meta():
    return json.loads((ARENA_OUT / "arena_meta.json").read_text())


def entry_letter():
    m = meta()
    return {e: GROUP_LETTER[v["group"]] for e, v in m["entries"].items()}


def scenes():
    return json.loads((TAB / "scenes_2026.json").read_text())["scenes"]


def load_trips():
    """tables/trips.npz as a dict of numpy columns (one entry per trip)."""
    z = np.load(TAB / "trips.npz", allow_pickle=False)
    return {k: z[k] for k in z.files}


def load_paths():
    """(xy in metres float64 (N, 2), offsets (n_trips + 1)): trip k is xy[off[k]:off[k+1]]."""
    z = np.load(TAB / "paths.npz")
    return z["xy_mm"].astype(np.float64) / 1000.0, z["off"]


def write_csv(path, rows, fields=None):
    rows = list(rows)
    fields = fields or list(rows[0])
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fields)
        w.writeheader()
        w.writerows(rows)


def read_csv(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def bilinear(field, pts, cell=0.1):
    """Field values at points (n, 2), as RouteMap.value does (bilinear, clipped to the grid)."""
    nx, ny = field.shape
    fx = np.clip(pts[:, 0] / cell, 0.0, nx - 1.001)
    fy = np.clip(pts[:, 1] / cell, 0.0, ny - 1.001)
    i, j = fx.astype(int), fy.astype(int)
    tx, ty = fx - i, fy - j
    return ((field[i, j] * (1 - tx) + field[i + 1, j] * tx) * (1 - ty)
            + (field[i, j + 1] * (1 - tx) + field[i + 1, j + 1] * tx) * ty)


def shape_dist(pts, shape):
    """Distance from points (n, 2) to one obstacle's surface (negative inside)."""
    d = pts - np.asarray(shape["center"])
    if shape["type"] == "cylinder":
        return np.hypot(d[:, 0], d[:, 1]) - shape["radius"]
    c, s = np.cos(shape.get("yaw", 0.0)), np.sin(shape.get("yaw", 0.0))
    lx, ly = c * d[:, 0] + s * d[:, 1], -s * d[:, 0] + c * d[:, 1]
    qx, qy = np.abs(lx) - shape["half"][0], np.abs(ly) - shape["half"][1]
    return np.hypot(np.maximum(qx, 0), np.maximum(qy, 0)) + np.minimum(np.maximum(qx, qy), 0)


def wilson(k, n, z=1.96):
    """Wilson 95 % interval of a share (treats trips as independent: they are not, so it is only a
    rough guide; scene-level bootstraps are used where a claim rests on it)."""
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (c - h, c + h)


def pair_label(a, b):
    """Unordered pairing label of two group letters, designs first: 'A-B', 'B-RS', ..."""
    order = ["A", "B", "C", "D", "RS", "LS", "LP", "LH"]
    x, y = sorted((a, b), key=order.index)
    return f"{x}-{y}"


def trip_classes(T):
    """Pair classes of every trip (list of lists). 'A-A own' = a run with its own copy, 'A-A' = two
    different runs of A, 'A-B' ...; with a partner that is not under test: 'A+R_leads' (by partner
    id) and 'A+RS' (by partner family)."""
    g0, g1 = T["g0"].astype(str), T["g1"].astype(str)
    e0, e1 = T["end0"].astype(str), T["end1"].astype(str)
    res = []
    for k in range(len(g0)):
        a, b = g0[k], g1[k]
        if a in DESIGNS and b in DESIGNS:
            res.append([pair_label(a, b) + (" own" if e0[k] == e1[k] else "")])
        else:
            d, o, oid = (a, b, e1[k]) if a in DESIGNS else (b, a, e0[k])
            res.append([f"{d}+{oid}", f"{d}+{o}"])
    return res


def class_index(T):
    """{(task, class): array of trip indices}."""
    from collections import defaultdict
    by = defaultdict(list)
    task = T["task"].astype(str)
    for k, cs in enumerate(trip_classes(T)):
        for c in cs:
            by[(task[k], c)].append(k)
    return {k: np.asarray(v) for k, v in by.items()}


def boot_ci(values, rng, draws=4000):
    """95 % percentile bootstrap interval of the mean of `values` (resampled as units)."""
    v = np.asarray(values, float)
    if len(v) < 2:
        return (float("nan"), float("nan"))
    b = v[rng.integers(0, len(v), (draws, len(v)))].mean(1)
    return tuple(np.percentile(b, [2.5, 97.5]))


# ---- plotting helpers (matplotlib is imported only when these are called) ---------------------------
def setup_mpl():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"figure.dpi": 150, "savefig.dpi": 150, "font.size": 9, "axes.titlesize": 10,
                         "axes.spines.top": False, "axes.spines.right": False, "savefig.bbox": "tight"})
    return plt


def draw_scene(ax, sc, zoom=None, labels=True, front_names=None):
    """Obstacles, start pose of the bar (end 0 = square, end 1 = triangle) and the goal circle."""
    from matplotlib.patches import Circle, Polygon
    for o in sc["obstacles"]:
        if o["type"] == "cylinder":
            ax.add_patch(Circle(o["center"], o["radius"], fc="#bdbdbd", ec="#555555", lw=0.6, zorder=1))
        else:
            hx, hy = o["half"]
            c, s = np.cos(o.get("yaw", 0.0)), np.sin(o.get("yaw", 0.0))
            pts = [(o["center"][0] + c * x - s * y, o["center"][1] + s * x + c * y)
                   for x, y in ((hx, hy), (-hx, hy), (-hx, -hy), (hx, -hy))]
            ax.add_patch(Polygon(pts, closed=True, fc="#bdbdbd", ec="#555555", lw=0.6, zorder=1))
    r0, r1 = sc["robot0_start"], sc["robot1_start"]
    ax.plot([r0[0], r1[0]], [r0[1], r1[1]], "-", color="k", lw=2.0, zorder=5)
    ax.plot(*r0, "s", color="k", ms=5, zorder=6)
    ax.plot(*r1, "^", color="k", ms=6, zorder=6)
    ax.add_patch(Circle(sc["goal"], 0.25, fc="none", ec="k", lw=1.2, ls="--", zorder=6))
    ax.plot(*sc["goal"], "+", color="k", ms=7, zorder=6)
    w, h = sc["arena"]
    ax.plot([0, w, w, 0, 0], [0, 0, h, h, 0], color="#555555", lw=0.8)
    ax.set_aspect("equal")
    if zoom is None:
        ax.set_xlim(-0.2, w + 0.2)
        ax.set_ylim(-0.2, h + 0.2)
    else:
        ax.set_xlim(zoom[0], zoom[1])
        ax.set_ylim(zoom[2], zoom[3])
    ax.set_xticks([])
    ax.set_yticks([])


def draw_path(ax, p, outcome, lw=0.8, alpha=0.7, marker=True):
    c = OUTCOME_COLOR[outcome]
    ax.plot(p[:, 0], p[:, 1], "-", color=c, lw=lw, alpha=alpha, zorder=3)
    if marker and outcome != "success":
        ax.plot(p[-1, 0], p[-1, 1], {"collision": "x", "detach": "D", "timeout": "o", "drop": "v"}[outcome],
                color=c, ms=4.5, mew=1.2, mfc="none", zorder=4)


def outcome_legend(ax, loc="upper right", **kw):
    from matplotlib.lines import Line2D
    hs = [Line2D([], [], color=OUTCOME_COLOR["success"], lw=1.5, label="success"),
          Line2D([], [], color=OUTCOME_COLOR["collision"], lw=1.5, marker="x", label="collision"),
          Line2D([], [], color=OUTCOME_COLOR["detach"], lw=1.5, marker="D", mfc="none", label="bar torn loose"),
          Line2D([], [], color=OUTCOME_COLOR["timeout"], lw=1.5, marker="o", mfc="none", label="time out")]
    ax.legend(handles=hs, loc=loc, fontsize=7, frameon=True, **kw)
