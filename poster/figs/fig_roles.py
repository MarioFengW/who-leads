"""Ryan's line: leads against follows, final test (unseen rooms). One dot per training run, mean large."""

import csv
import json
from pathlib import Path

from style import GRID, INK, INK2, LABEL, NEUTRAL, ORANGE, SMALL, fig_mm, save

DATA = Path(__file__).resolve().parents[1] / "data" / "rolecarry"


def per_seed() -> dict[str, dict[str, tuple[float, float]]]:
    """{arm: {seed: (leads %, follows %)}}. leads = mean success over the rows 'follower' and
    'leader>follower'; follows = took the partner's way in row 'detour_strong' (numbers.json, final_roles)."""
    cell = {}
    for r in csv.DictReader((DATA / "final_by_seed.csv").open()):
        cell[r["arm"], r["seed"], r["partner_script"]] = r
    out = {}
    for arm, seed in sorted({(a, s) for a, s, _ in cell}):
        lead = (float(cell[arm, seed, "follower"]["success"]) + float(cell[arm, seed, "leader>follower"]["success"])) / 2
        follow = float(cell[arm, seed, "detour_strong"]["took_partners_way"])
        out.setdefault(arm, {})[seed] = (100 * lead, 100 * follow)
    # the formula must give the per-seed values Ryan lists for his final policy
    listed = json.loads((DATA / "numbers.json").read_text())["final_roles"]["P5H_per_seed_leads_follows"]
    for seed, (a, b) in listed.items():
        got = out["P5H"][seed]
        assert abs(got[0] - 100 * a) < 0.15 and abs(got[1] - 100 * b) < 0.15, (seed, got, a, b)
    return out


def main(w=205, h=190):
    d = per_seed()
    fig = fig_mm(w, h)
    ax = fig.add_axes([0.20, 0.17, 0.76, 0.78])
    for v in (0, 25, 50, 75, 100):
        ax.axhline(v, color=GRID, lw=1.2, zorder=0)
        ax.axvline(v, color=GRID, lw=1.2, zorder=0)
    shown = [
        ("B640x4", "only ever led", NEUTRAL, "o", (6, 7), "left"),
        ("comply", "only follows\n(a script)", NEUTRAL, "s", (7, -1), "left"),
        ("P5H", "learns both roles", ORANGE, "o", (0, 12), "center"),
    ]
    for arm, label, color, marker, (dx, dy), ha in shown:
        pts = list(d[arm].values())
        mx, my = sum(p[0] for p in pts) / len(pts), sum(p[1] for p in pts) / len(pts)
        if len(pts) > 1:
            ax.scatter([p[0] for p in pts], [p[1] for p in pts], s=150, color=color, alpha=0.45, lw=0, zorder=2)
        ax.scatter([mx], [my], s=620, color=color, marker=marker, edgecolor="white", lw=2.5, zorder=3)
        ax.text(mx + dx, my + dy, label, ha=ha, va="center", fontsize=LABEL, color=INK,
                fontweight="bold" if arm == "P5H" else "normal", linespacing=0.95)
    ax.set_xlim(-6, 104)
    ax.set_ylim(-6, 104)
    ax.set_xticks([0, 25, 50, 75, 100], ["0", "25", "50", "75", "100%"])
    ax.set_yticks([0, 25, 50, 75, 100], ["0", "25", "50", "75", "100%"])
    ax.set_xlabel("leads when the partner will not", fontsize=SMALL, color=INK2, labelpad=8)
    ax.set_ylabel("follows when the partner insists", fontsize=SMALL, color=INK2, labelpad=8)
    for s in ("left", "bottom"):
        ax.spines[s].set_visible(False)
    save(fig, "roles")


if __name__ == "__main__":
    main()
