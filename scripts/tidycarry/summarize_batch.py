"""Summarize analyzed runs (after sweep_checkpoints.sh): one JSON row per run and model, plus a
grid of bar paths per run.

    python scripts/tidycarry/summarize_batch.py OUT_DIR RUN_DIR...

Writes OUT_DIR/summary.jsonl (per run, per model in {best, final}, per scene kind: scenario counts,
grip-loss details, speeds, post side) and OUT_DIR/<run>_<kind>.png (first 16 trips of the best
model: bar-centre path, obstacles, goal; colour = scenario).
"""

from __future__ import annotations

import json
import statistics as st
import sys
from collections import Counter
from pathlib import Path

COLORS = {"success": "tab:green", "grip_lost": "tab:red", "frozen": "0.4",
          "at_goal_unsettled": "tab:purple", "stalled_partway": "tab:orange",
          "wandering": "tab:blue"}


def med(xs):
    xs = [x for x in xs if x is not None]
    return round(st.median(xs), 2) if xs else None


def summarize(rows: list[dict]) -> dict:
    n = len(rows)
    grip = [r for r in rows if r["scenario"] == "grip_lost"]
    out = {
        "n": n, "scenarios": dict(Counter(r["scenario"] for r in rows).most_common()),
        "bumped_trips": sum(r["bump_decisions"] > 0 for r in rows),
        "median_progress": med([r["progress"] for r in rows]),
        "median_speed_moving": med([r["mean_speed_moving"] for r in rows]),
        "median_time_success": med([r["time"] for r in rows if r["outcome"] == "success"]),
        "carry_lengthwise": med([r["carry_lengthwise"] for r in rows]),
        "grip_lost": {
            "n": len(grip),
            "bumped_first": sum(r["bump_decisions"] > 0 for r in grip),
            "bumped_what": dict(Counter(b for r in grip for b in r["bumped"]).most_common(6)),
            "first_detach": dict(Counter(r["detach"][0] for r in grip if r["detach"])),
            "peak_wrench_last": [r["peak_wrench_last"] for r in grip[:3]],
            "median_time": med([r["time"] for r in grip]),
            "median_progress": med([r["progress"] for r in grip]),
        },
    }
    blocked = [r for r in rows if r.get("blocked")]
    if blocked:
        out["blocked"] = {"n": len(blocked),
                          "success": sum(r["outcome"] == "success" for r in blocked),
                          "post_side": dict(Counter(r["post_side"] for r in blocked))}
        clear = [r for r in rows if not r.get("blocked")]
        out["clear"] = {"n": len(clear), "success": sum(r["outcome"] == "success" for r in clear)}
    return out


def grid(run: Path, folder: str, kind: str, rows: list[dict], png: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle, Rectangle

    sel = [r for r in rows if r["kind"] == kind][:16]
    fig, axes = plt.subplots(4, 4, figsize=(12, 12 * 0.8))
    for ax, r in zip(axes.flat, sel, strict=False):
        rep = json.loads((run / folder / "replays" / f"{kind}_{r['i']:03d}.json").read_text())
        sc = rep["scene"]
        w, h = sc["arena"]
        ax.add_patch(Rectangle((0, 0), w, h, fill=False, ec="k"))
        for o in sc.get("obstacles", []):
            if o.get("type") == "cylinder":
                ax.add_patch(Circle(o["center"], o["radius"], color="0.6"))
            else:
                hx, hy = o["half"][:2]
                ax.add_patch(Rectangle((o["center"][0] - hx, o["center"][1] - hy), 2 * hx, 2 * hy,
                                       color="0.6"))
        ax.add_patch(Circle(sc["goal"], 0.25, fill=False, ec="green", lw=1.5))
        xs = [f["bar"]["pos"][0] for f in rep["frames"]]
        ys = [f["bar"]["pos"][1] for f in rep["frames"]]
        ax.plot(xs, ys, color=COLORS[r["scenario"]], lw=1.4)
        ax.plot(xs[0], ys[0], "ko", ms=3)
        ax.set_title(f"{r['scenario']} {r['time']:.0f}s", fontsize=8)
        ax.set_xlim(-0.2, w + 0.2)
        ax.set_ylim(-0.2, h + 0.2)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
    for ax in list(axes.flat)[len(sel):]:
        ax.axis("off")
    fig.suptitle(f"{run.name} ({folder}) {kind}", fontsize=11)
    fig.tight_layout()
    fig.savefig(png, dpi=80)
    plt.close(fig)


def main() -> None:
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    lines = []
    for rd in map(Path, sys.argv[2:]):
        best = json.loads((rd / "best.json").read_text())
        for model, folder in (("best", "analysis_best"), ("final", "analysis")):
            rows = [json.loads(x) for x in open(rd / folder / "trips.jsonl")]
            for kind in dict.fromkeys(r["kind"] for r in rows):
                kr = [r for r in rows if r["kind"] == kind]
                lines.append({"run": rd.name, "model": model,
                              "checkpoint": best["best"] if model == "best" else "model",
                              "kind": kind, **summarize(kr)})
                if model == "best":
                    grid(rd, folder, kind, rows, out / f"{rd.name}_{kind}.png")
        lines.append({"run": rd.name, "model": "sweep", "scores": best["scores"]})
    (out / "summary.jsonl").write_text("".join(json.dumps(x) + "\n" for x in lines))


if __name__ == "__main__":
    main()
