"""Own copy against never-met partners, control and adaptive recipe, three tasks."""

from agg import load, per_seed
from style import GRID, INK, INK2, LABEL, NEUTRAL, ORANGE, SMALL, fig_mm, save

ARMS = [("PL_B", "practised only with itself", NEUTRAL), ("keep", "our recipe", ORANGE)]
TASKS = [("T1", "1 obstacle"), ("T4", "4 obstacles"), ("T8", "8 obstacles")]


def main(w=370, h=185):
    rows = load()
    fig = fig_mm(w, h)
    axes = fig.subplots(1, 3, sharey=True)
    fig.subplots_adjust(left=0.105, right=0.985, top=0.80, bottom=0.17, wspace=0.16)
    for ax, (task, title) in zip(axes, TASKS):
        for y in (0, 25, 50, 75, 100):
            ax.axhline(y, color=GRID, lw=1.2, zorder=0)
        ends = {}
        for arm, _, color in ARMS:
            own, par = per_seed(rows, arm, task, "own"), per_seed(rows, arm, task, "partners")
            for s in own:
                ax.plot([0, 1], [own[s], par[s]], color=color, lw=1.2, alpha=0.35, zorder=2)
            a, b = sum(own.values()) / len(own), sum(par.values()) / len(par)
            ax.plot([0, 1], [a, b], color=color, lw=4.5, marker="o", ms=13, mec="white", mew=2, zorder=3)
            ends[arm] = (a, b, color)
        # value labels; nudge apart when two ends are close
        for side, x, ha, dx in ((0, 0, "right", -0.09), (1, 1, "left", 0.09)):
            vals = sorted(((ends[a][side], a) for a in ends), reverse=True)
            ys = [v for v, _ in vals]
            if ys[0] - ys[1] < 9:
                mid = (ys[0] + ys[1]) / 2
                ys = [mid + 4.5, mid - 4.5]
            for (v, arm), y in zip(vals, ys):
                ax.text(x + dx, y, f"{v:.0f}", ha=ha, va="center", fontsize=LABEL,
                        fontweight="bold" if arm == "keep" else "normal", color=INK)
        ax.set_xlim(-0.42, 1.42)
        ax.set_ylim(-3, 103)
        ax.set_xticks([0, 1], ["its own\ncopy", "never-met\npartner"], fontsize=SMALL, color=INK)
        ax.set_title(title, fontsize=LABEL, fontweight="bold", pad=14)
        ax.spines["left"].set_visible(False)
        ax.spines["bottom"].set_color(GRID)
    axes[0].set_yticks([0, 25, 50, 75, 100], ["0", "25", "50", "75", "100%"])
    axes[0].set_ylabel("trips that succeed", fontsize=SMALL, color=INK2)
    # legend drawn as line samples above the panels
    from matplotlib.lines import Line2D
    for x0, color, text, bold in ((0.105, ORANGE, "our recipe", True), (0.40, NEUTRAL, "practised only with itself", False)):
        fig.add_artist(Line2D([x0, x0 + 0.05], [0.955, 0.955], color=color, lw=4.5, marker="o", ms=11,
                              mec="white", mew=2, markevery=[1]))
        fig.text(x0 + 0.065, 0.955, text, fontsize=LABEL, va="center", fontweight="bold" if bold else "normal")
    save(fig, "gap")


if __name__ == "__main__":
    main()
