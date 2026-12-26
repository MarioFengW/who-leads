"""What goes wrong: outcome shares, control and recipe, own copy and never-met partners."""

from agg import load, outcome_mix
from style import GREEN, INK, LABEL, NEUTRAL, SMALL, VIOLET, fig_mm, save

GROUPS = [
    ("success", ["success"], GREEN),
    ("the pair fails to agree", ["grip_lost", "at_goal_unsettled", "wandering", "stalled_partway"], VIOLET),
    ("hits an obstacle", ["collided"], NEUTRAL),
]
ROWS = [("PL_B", True, "itself only, own copy"), ("PL_B", False, "itself only, stranger"),
        ("keep", True, "our recipe, own copy"), ("keep", False, "our recipe, stranger")]
TASKS = [("T1", "1 obstacle"), ("T8", "8 obstacles")]


def main(w=370, h=170):
    rows = load()
    fig = fig_mm(w, h)
    axes = fig.subplots(1, 2, sharey=True)
    fig.subplots_adjust(left=0.30, right=0.985, top=0.80, bottom=0.03, wspace=0.08)
    for ax, (task, title) in zip(axes, TASKS):
        for i, (arm, own, _) in enumerate(ROWS):
            mix, _ = outcome_mix(rows, arm, task, own)
            y = i + (0.25 if i >= 2 else 0)
            left = 0.0
            for _, keys, color in GROUPS:
                v = sum(mix[k] for k in keys)
                ax.barh(y, v - 0.8, left=left + 0.4, height=0.72, color=color, lw=0)
                if v >= 11:
                    ax.text(left + v / 2, y, f"{v:.0f}", ha="center", va="center", fontsize=SMALL,
                            color="white", fontweight="bold")
                left += v
        ax.set_xlim(0, 100)
        ax.set_ylim(4.0, -0.6)
        ax.set_title(title, fontsize=LABEL, fontweight="bold", pad=10)
        ax.set_xticks([])
        for s in ax.spines.values():
            s.set_visible(False)
    axes[0].set_yticks([0, 1, 2.25, 3.25], [r[2] for r in ROWS], fontsize=SMALL, color=INK)
    from matplotlib.patches import Rectangle
    x, aspect = 0.02, fig.get_figwidth() / fig.get_figheight()
    for name, _, color in GROUPS:
        fig.add_artist(Rectangle((x, 0.93), 0.028, 0.028 * aspect, fc=color, ec="none"))
        fig.text(x + 0.036, 0.954, name, fontsize=SMALL, va="center", color=INK)
        x += 0.036 + 0.0128 * len(name) + 0.045
    save(fig, "failures")


if __name__ == "__main__":
    main()
