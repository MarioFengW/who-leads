"""Recipes against each never-met partner family, one obstacle: which strangers work."""

import matplotlib.colors as mc

from agg import AUDIT, EXAM, by_family, load
from style import BLUES, INK, INK2, LABEL, SMALL, fig_mm, save

ARMS = [
    ("PL_B", "Itself only"),
    ("plain", "Varied\npartners"),
    ("nomem", "+ guess\nhead"),
    ("keep", "Our recipe"),
]
VAL = ["s50", "s57", "s53", "s55"]
AUD = ["s13", "s64", "s66", "g32", "g33", "all_s1"]


def main(w=370, h=185, task="T1", arms=ARMS, name="partners", box=(0.20, 0.02, 0.795, 0.80)):
    rows = load()
    cmap = mc.LinearSegmentedColormap.from_list("b", ["#ffffff", *BLUES[:7]])
    fig = fig_mm(w, h)
    ax = fig.add_axes(list(box))
    cols = [("val", p) for p in VAL] + [("aud", p) for p in AUD]
    xs = [i + (0.35 if kind == "aud" else 0) for i, (kind, _) in enumerate(cols)]
    for j, (arm, label) in enumerate(arms):
        fam = {"val": by_family(rows, arm, task, EXAM), "aud": by_family(rows, arm, task, AUDIT, marks=("48",))}
        for x, (kind, p) in zip(xs, cols):
            v = fam[kind][p][0]
            ax.add_patch(__import__("matplotlib").patches.FancyBboxPatch(
                (x + 0.03, j + 0.04), 0.94, 0.92, boxstyle="round,pad=0,rounding_size=0.05",
                fc=cmap(v / 70), ec="none"))
            ax.text(x + 0.5, j + 0.5, f"{v:.0f}", ha="center", va="center", fontsize=LABEL,
                    fontweight="bold" if arm == "keep" else "normal",
                    color="white" if v > 42 else INK)
        ax.text(-0.15, j + 0.5, label, ha="right", va="center", fontsize=LABEL,
                fontweight="bold" if arm == "keep" else "normal", linespacing=1.05)
    for i, (x, (kind, _)) in enumerate(zip(xs, cols)):
        ax.text(x + 0.5, -0.12, f"P{i + 1}", ha="center", va="bottom", fontsize=SMALL, color=INK2)
    ax.text(2.0, -0.62, "validation partners", ha="center", va="bottom", fontsize=SMALL, fontweight="bold")
    ax.text(7.35, -0.62, "six more never-met robots", ha="center", va="bottom",
            fontsize=SMALL, fontweight="bold")
    ax.plot([0.05, 3.95], [-0.52, -0.52], color=INK2, lw=1.5, clip_on=False)
    ax.plot([4.4, 10.3], [-0.52, -0.52], color=INK2, lw=1.5, clip_on=False)
    ax.set_xlim(0, 10.36)
    ax.set_ylim(len(arms), 0)
    ax.axis("off")
    save(fig, name)


if __name__ == "__main__":
    main()
    # two rows for the arena layout: the control and the final recipe
    main(h=88, arms=[("PL_B", "D  itself only"), ("keep", "B  many partners")], name="partners2",
         box=(0.235, 0.03, 0.76, 0.62))
