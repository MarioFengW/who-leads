"""Evidence figures for the poster, drawn from numbers.json (no simulator needed).

uv run --extra plot python docs/poster_context/rolecarry/make_assets.py
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
N = json.loads((HERE / "numbers.json").read_text())
INK, MUTED, GRID, GREY, ORANGE = "#16202c", "#4d5a69", "#e3e8ed", "#7b8896", "#f47230"
plt.rcParams.update({"font.size": 13, "text.color": INK, "axes.edgecolor": MUTED})
plt.rcParams["svg.fonttype"] = "none"


def save(fig, name):
    for ext in ("png", "svg"):
        fig.savefig(
            HERE / "assets" / f"{name}.{ext}", dpi=200, bbox_inches="tight", facecolor="white"
        )
    plt.close(fig)


def stage1():
    J = N["journey_stage1"]
    fig, ax = plt.subplots(figsize=(9.5, 4.6))
    for k, (_, v, _) in enumerate(J["steps"]):
        ax.barh(k, v, height=0.42, color=ORANGE if k == len(J["steps"]) - 1 else GREY)
        ax.text(v + 0.012, k, f"{v:.0%}", va="center", weight="bold", fontsize=14)
    ax.set_yticks(range(len(J["steps"])), [s[0] for s in J["steps"]])
    g = J["script_that_knows_the_route"]
    ax.axvline(g, color=MUTED, lw=1.5, ls=(0, (6, 4)), zorder=0)
    ax.text(
        g, -0.75, f"script that knows the route: {g:.0%}", ha="center", color=MUTED, fontsize=12
    )
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_xticks([])
    ax.tick_params(length=0)
    ax.spines[["top", "right", "bottom"]].set_visible(False)
    title = "Learning to lead a passive partner (development rooms)"
    ax.set_title(title, loc="left", weight="bold", pad=26)
    save(fig, "fig_stage1_ladder")


def stage2():
    R = {r[0].split(" ")[0]: r for r in N["journey_stage2"]["rows"]}
    text = {  # arm: (label, dx, dy, horizontal alignment)
        "B640x4_s27": ("1  Passive partners: only leads", 0.0, 0.05, "left"),
        "S2P": ("2  Varied partners: now it only follows", -0.025, 0.0, "right"),
        "S2I": ("3  + penalty when nobody leads", 0.035, 0.0, "left"),
        "S2B": ("4x data without\nthe penalty", 0.03, 0.0, "left"),
        "S2IB": ("4  + 4x data:\ndoes both", 0.03, -0.02, "left"),
        "P5H": ("5  Final policy", -0.025, 0.03, "right"),
    }
    fig, ax = plt.subplots(figsize=(8.6, 7))
    ax.add_patch(plt.Rectangle((0.5, 0.5), 0.5, 0.5, color="#fdf0e8", zorder=0))
    ax.text(0.985, 0.955, "does both", ha="right", color=INK, weight="bold")
    path = [R[k][7:9] for k in ("B640x4_s27", "S2P", "S2I", "S2IB", "P5H")]
    ax.plot([p[1] for p in path], [p[0] for p in path], color="#c6ced7", lw=3, zorder=1)
    for k, (s, dx, dy, ha) in text.items():
        lead, follow = R[k][7:9]
        ax.scatter(
            follow,
            lead,
            s=170,
            color=ORANGE if k == "P5H" else GREY,
            edgecolor="white",
            lw=2,
            zorder=3,
        )
        ax.text(
            follow + dx, lead + dy, s, ha=ha, va="center", weight="bold" if k == "P5H" else "normal"
        )
    ax.set(xlim=(-0.03, 1), ylim=(-0.03, 1))
    ticks = [0, 0.25, 0.5, 0.75, 1]
    ax.set_xticks(ticks, [f"{t:.0%}" for t in ticks])
    ax.set_yticks(ticks, [f"{t:.0%}" for t in ticks])
    ax.grid(color=GRID, lw=1)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_xlabel("Follows: takes the partner's longer way")
    ax.set_ylabel("Leads: finishes when the partner does not")
    ax.set_title("From one role to both (development rooms)", loc="left", weight="bold", pad=14)
    save(fig, "fig_stage2_path")


if __name__ == "__main__":
    stage1()
    stage2()
