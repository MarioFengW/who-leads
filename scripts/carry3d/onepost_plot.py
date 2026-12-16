"""Plot Bar paths from an onepost_eval.py result: walls, post, start, goal ring, path by outcome.

usage: onepost_plot.py EVAL_JSON OUT_PNG [--mode both] [--order AB] [--n 8] [--seed 0]
       [--label BLOCKED|CLEAR] [--fail-only]
Picks --n random episodes (seeded) among the matching rows. A --task corridor result is drawn in its
corridor (its scenes rebuilt from src/cocarry/corridor.py).
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from cocarry import corridor  # noqa: E402
from cocarry import onepost as op  # noqa: E402

COLORS = {"success": "tab:green", "timeout": "tab:orange", "collision": "tab:red",
          "detach": "tab:purple", "drop": "black"}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("eval_json", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--mode")
    p.add_argument("--order")
    p.add_argument("--label")
    p.add_argument("--n", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--fail-only", action="store_true")
    p.add_argument("--allow-sampled", action="store_true",
                   help="plot an eval run with sampled (noisy) actions; the title says so")
    a = p.parse_args()
    data = json.loads(a.eval_json.read_text())
    sampled = data.get("sample_std") is not None
    if sampled and not a.allow_sampled:
        p.error(f"{a.eval_json} used sampled actions (std {data['sample_std']}); pass --allow-sampled")
    is_corridor = data.get("task") == "corridor"
    scenes = (corridor.eval_scenes(data["n"], key=data["eval_key"]) if is_corridor
              else op.eval_scenes(data["n"], key=data["eval_key"]))
    rows = [r for r in data["rows"]
            if (a.mode is None or r["mode"] == a.mode) and (a.order is None or r["order"] == a.order)
            and (a.label is None or r["label"] == a.label)
            and (not a.fail_only or r["outcome"] != "success")]
    rng = np.random.default_rng(a.seed)
    pick = [rows[i] for i in sorted(rng.choice(len(rows), min(a.n, len(rows)), replace=False))]
    cols = min(4, len(pick))
    nrow = int(np.ceil(len(pick) / cols))
    (x0, x1), (y0, y1) = corridor.CORRIDOR_ARENA if is_corridor else op.ONEPOST_ARENA
    if is_corridor:
        cols = min(2, len(pick))
        nrow = int(np.ceil(len(pick) / cols))
    size = (8.4, 3.0) if is_corridor else (4.2, 4.4)
    fig, axes = plt.subplots(nrow, cols, figsize=(size[0] * cols, size[1] * nrow), squeeze=False)
    for ax, r in zip(axes.ravel(), pick):
        sc = scenes[r["k"]]
        ax.add_patch(plt.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, lw=2))
        if not data.get("no_post"):
            ax.add_patch(plt.Circle(sc.post, sc.radius, color="k"))
        ax.add_patch(plt.Circle(sc.goal, 0.25, fill=False, color="g", ls="--"))
        path = np.asarray(r["path"])
        ax.plot(path[:, 0], path[:, 1], color=COLORS.get(r["outcome"], "gray"), lw=1.8)
        ax.plot(*sc.start, "bo", ms=5)
        ax.plot(*sc.goal, "g*", ms=10)
        where = (f"{r['direction']}-bound, post {r['offset_side']}, passed {r.get('side_world')}"
                 if is_corridor else f"{r['label']}")
        ax.set_title(f"k{r['k']} {r['order']} {r['mode']}\n{where} {r['outcome']} "
                     f"end {r['end_dist_m']:.2f} m side {r['side']}", fontsize=8)
        ax.set_xlim(x0 - 0.1, x1 + 0.1); ax.set_ylim(y0 - 0.1, y1 + 0.1)
        ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
    for ax in axes.ravel()[len(pick):]:
        ax.axis("off")
    fig.suptitle(("SAMPLED actions std " + str(data["sample_std"]) + " - " if sampled else "")
                 + f"{a.eval_json.name}: Bar centre path (green ok, orange timeout, red crash, purple "
                 "grip lost); blue = start, star/dashed = goal 25 cm, black = post", fontsize=9)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out, dpi=80, bbox_inches="tight")


if __name__ == "__main__":
    main()
