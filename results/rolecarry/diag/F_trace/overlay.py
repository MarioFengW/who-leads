"""Top-down overlay, geo vs G_anneal on the same real-start scenes: the bar every 0.8 s (learner end
dotted), obstacles, goal. Usage: overlay.py OUT.png k k k ..."""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, Polygon

REPO = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO / "src"))
from who_leads.rolecarry.bank import SceneBank, bank_name  # noqa: E402

D = Path(__file__).resolve().parent
banks = {t: SceneBank(REPO / "cache/rolecarry/banks" / bank_name(t, "eval", 0, 512)) for t in ("T1", "T4", "T8")}


def ends(z):
    u = np.stack([np.cos(z["yaw"]), np.sin(z["yaw"])], 1)
    p = np.stack([-u[:, 1], u[:, 0]], 1)
    a, aw = z["a"][0], z["a_world"][0]
    s = 1.0 if np.linalg.norm(a[0] * u[0] + a[1] * p[0] - aw) < np.linalg.norm(-a[0] * u[0] - a[1] * p[0] - aw) else -1.0
    x = s * u  # toward the partner
    return z["bar"] - 0.9 * x, z["bar"] + 0.9 * x  # learner end, partner end


ks = [int(k) for k in sys.argv[2:]]
fig, axs = plt.subplots(2, (len(ks) + 1) // 2, figsize=(5 * ((len(ks) + 1) // 2), 10))
for ax, k in zip(axs.flat, ks):
    runs = {}
    for name, folder, col in (("geo", "skip0/geo", "tab:orange"), ("G_anneal", "G_skip0/G_anneal", "tab:blue")):
        z = np.load(D / folder / f"ep{k:04d}.npz", allow_pickle=True)
        runs[name] = (z, json.loads(str(z["meta"])), col)
    m = runs["geo"][1]
    sc = banks[m["task"]].scenes[m["bank_index"]]
    for o in sc.obstacles:
        if o.type == "cylinder":
            ax.add_patch(Circle(o.center, o.radius, color="0.6"))
        else:
            c, h, y = np.array(o.center), np.array(o.half), o.yaw
            R = np.array([[np.cos(y), -np.sin(y)], [np.sin(y), np.cos(y)]])
            ax.add_patch(Polygon(c + (R @ (np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * h).T).T, color="0.6"))
    ax.add_patch(Circle(sc.goal, 0.25, color="tab:green", alpha=0.4))
    for name, (z, meta, col) in runs.items():
        le, pe = ends(z)
        t = z["t"]
        idx = np.searchsorted(t, np.arange(0, min(t[-1], 14), 0.8))
        for j, i in enumerate(idx):
            ax.plot([le[i, 0], pe[i, 0]], [le[i, 1], pe[i, 1]], "-", color=col, alpha=0.3 + 0.7 * (j == 0), lw=2)
            ax.plot(le[i, 0], le[i, 1], "o", color=col, ms=3)
        ax.plot(z["bar"][:, 0], z["bar"][:, 1], "-", color=col, lw=1, label=f"{name}: {meta['kind']} {meta['time']:.1f}s")
        if meta["outcome"] != "success":
            ax.plot(*le[-1], "x", color="red", ms=10, mew=2)
            ax.plot([le[-1, 0], pe[-1, 0]], [le[-1, 1], pe[-1, 1]], "-", color="red", lw=2)
    b0 = runs["geo"][0]["bar"][0]
    ax.set_xlim(b0[0] - 4, b0[0] + 4); ax.set_ylim(b0[1] - 4, b0[1] + 4); ax.set_aspect("equal")
    ax.set_title(f"k{k} {m['task']} bank {m['bank_index']} (dot = learner end, first 14 s)", fontsize=9)
    ax.legend(fontsize=7, loc="lower left")
fig.tight_layout(); fig.savefig(sys.argv[1], dpi=80)
