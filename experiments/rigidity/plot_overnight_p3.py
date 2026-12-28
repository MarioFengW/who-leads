"""Generate overnight Propuesta 2b + Propuesta 3 figures (fig4 updated + fig5)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402


def _err(ci: dict) -> tuple[float, float, float]:
    m = 100.0 * ci["mean"]
    return m, max(0.0, m - 100.0 * ci["lo"]), max(0.0, 100.0 * ci["hi"] - m)


def plot_state_cov_full(ov: dict, out_path: Path) -> None:
    cand = ("R0", "state_cov_yz250", "state_cov250", "two_mode", "varied250")
    arms = [a for a in cand if a in ov["learned_cp"]]
    colors = {
        "R0": "#bf616a",
        "state_cov_yz250": "#e5a973",
        "state_cov250": "#d08770",
        "two_mode": "#ebcb8b",
        "varied250": "#2e8b57",
    }
    labels = {
        "R0": "R0\n(fixed)",
        "state_cov_yz250": "state_cov_yz\n(fixed+dy,dz)",
        "state_cov250": "state_cov250\n(+excursion)",
        "two_mode": "two_mode\n(2-mode)",
        "varied250": "varied250\n(varied)",
    }

    fig, axes = plt.subplots(1, 2, figsize=(14.0, 4.7), dpi=200)

    # Panel A: OOD spatial vs partner initiative
    ax = axes[0]
    conds = ["dy_p05", "dy_m05", "in_come", "in_stay", "come_then_stay", "stay_then_come"]
    clabels = ["dy +5cm", "dy -5cm", "come", "stay", "come->stay", "stay->come"]
    x = np.arange(len(conds))
    w = 0.78 / len(arms)
    for j, a in enumerate(arms):
        ms, los, his = [], [], []
        for c in conds:
            m, lo, hi = _err(ov["ood"][a][c]["success"])
            ms.append(m)
            los.append(lo)
            his.append(hi)
        ax.bar(
            x + (j - (len(arms) - 1) / 2) * w,
            ms,
            width=w,
            yerr=[los, his],
            label=a,
            color=colors[a],
            capsize=1.8,
            edgecolor="black",
            linewidth=0.5,
        )
    ax.axvline(1.5, color="gray", linestyle=":", linewidth=1.1)
    ax.text(0.5, 104, "Spatial shift", ha="center", fontsize=8, color="#4c566a")
    ax.text(3.5, 104, "Partner initiative / switch", ha="center", fontsize=8, color="#4c566a")
    ax.set_xticks(x)
    ax.set_xticklabels(clabels, fontsize=8.5)
    ax.set_ylabel("Success rate (%) [95% CI]")
    ax.set_title("A. OvercookedV2 controls: spatial vs initiative (n=300)")
    ax.set_ylim(0, 113)
    ax.legend(fontsize=7.5, loc="lower left", ncol=2)
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    # Panel B: Role-adaptation span
    ax = axes[1]
    x2 = np.arange(len(arms))
    w2 = 0.27
    for j, (lbl, col, getter) in enumerate(
        [
            (
                "Learned cross-play (n=900)",
                "#2e8b57",
                lambda a: ov["learned_span"][a]["all"]["role_adaptation_span"],
            ),
            (
                "Learned cross-seed (n=600)",
                "#88c0d0",
                lambda a: ov["learned_span"][a]["cross"]["role_adaptation_span"],
            ),
            (
                "Mid-episode switch (n=300)",
                "#5e81ac",
                lambda a: ov["ood_switch_span"][a]["role_adaptation_span"],
            ),
        ]
    ):
        ms, los, his = [], [], []
        for a in arms:
            m, lo, hi = _err(getter(a))
            ms.append(m)
            los.append(lo)
            his.append(hi)
        ax.bar(
            x2 + (j - 1) * w2,
            ms,
            width=w2,
            yerr=[los, his],
            label=lbl,
            color=col,
            capsize=2.2,
            edgecolor="black",
            linewidth=0.5,
        )
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xticks(x2)
    ax.set_xticklabels([labels[a] for a in arms], fontsize=8)
    ax.set_ylabel("Role-adaptation span (pp) [95% CI]")
    ax.set_title("B. Authority span: state coverage vs initiative variety")
    ax.set_ylim(-10, 82)
    ax.legend(fontsize=8, loc="upper left")
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_late_yielding_p3(ov: dict, out_path: Path) -> None:
    p3_arms = [
        a
        for a in (
            "varied250",
            "varied_hold",
            "varied250_obs_yield",
            "varied250_obs_yield_w2",
            "varied250_clamp",
        )
        if a in ov["learned_cp"]
    ]
    colors = {
        "varied250": "#4c566a",
        "varied_hold": "#bf616a",
        "varied250_obs_yield": "#5e81ac",
        "varied250_obs_yield_w2": "#2e8b57",
        "varied250_clamp": "#b48ead",
    }
    short = {
        "varied250": "varied250\n(base)",
        "varied_hold": "varied_hold\n(priv. hold)",
        "varied250_obs_yield": "obs_yield\n(27D only)",
        "varied250_obs_yield_w2": "obs_yield\n(w2)",
        "varied250_clamp": "clamp\n(trained)",
    }

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.6), dpi=200)

    # Panel A: Strict cooperation on slow/late givers (base, late_150, delay200)
    ax = axes[0]
    metrics_a = [
        ("base", lambda a: ov["learned_cp"][a]["base"]["cooperative"]),
        ("late_150", lambda a: ov["learned_cp"][a]["late_150"]["cooperative"]),
        (
            "delay200 (OOD)",
            lambda a: ov["ood"][a]["delay200"]["cooperative"] if a in ov["ood"] else None,
        ),
    ]
    x = np.arange(len(metrics_a))
    w = 0.78 / len(p3_arms)
    for j, a in enumerate(p3_arms):
        ms, los, his = [], [], []
        for _, fn in metrics_a:
            ci = fn(a)
            if ci is None:
                ms.append(0.0)
                los.append(0.0)
                his.append(0.0)
            else:
                m, lo, hi = _err(ci)
                ms.append(m)
                los.append(lo)
                his.append(hi)
        ax.bar(
            x + (j - (len(p3_arms) - 1) / 2) * w,
            ms,
            width=w,
            yerr=[los, his],
            label=a,
            color=colors[a],
            capsize=2.0,
            edgecolor="black",
            linewidth=0.5,
        )
    ax.set_xticks(x)
    ax.set_xticklabels([m[0] for m in metrics_a], fontsize=9)
    ax.set_ylabel("Strict cooperative handover (%) [95% CI]")
    ax.set_title("A. Waiting for slow partners (strict cooperation)")
    ax.set_ylim(0, 105)
    ax.legend(fontsize=7.5, loc="upper right")
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    # Panel B: Preservation of come, stay, and impatient_150 success + role-adapt span
    ax = axes[1]
    metrics_b = [
        ("impatient_150", lambda a: ov["learned_cp"][a]["impatient_150"]["success"]),
        ("come", lambda a: ov["learned_cp"][a]["come"]["success"]),
        ("stay", lambda a: ov["learned_cp"][a]["stay"]["success"]),
        ("Role-adapt span", lambda a: ov["learned_span"][a]["all"]["role_adaptation_span"]),
    ]
    x2 = np.arange(len(metrics_b))
    for j, a in enumerate(p3_arms):
        ms, los, his = [], [], []
        for _, fn in metrics_b:
            m, lo, hi = _err(fn(a))
            ms.append(m)
            los.append(lo)
            his.append(hi)
        ax.bar(
            x2 + (j - (len(p3_arms) - 1) / 2) * w,
            ms,
            width=w,
            yerr=[los, his],
            label=short[a].replace("\n", " "),
            color=colors[a],
            capsize=2.0,
            edgecolor="black",
            linewidth=0.5,
        )
    ax.set_xticks(x2)
    ax.set_xticklabels([m[0] for m in metrics_b], fontsize=8.5)
    ax.set_ylabel("Success / Span (% or pp) [95% CI]")
    ax.set_title("B. Cost check on impatient, come, stay & authority span")
    ax.set_ylim(0, 110)
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--results-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "results",
    )
    ap.add_argument(
        "--fig-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "figures",
    )
    args = ap.parse_args()
    ov = json.loads(
        (args.results_dir / "overnight" / "overnight_summary.json").read_text(encoding="utf-8")
    )
    plot_state_cov_full(ov, args.fig_dir / "fig4_state_cov_factorial.png")
    plot_late_yielding_p3(ov, args.fig_dir / "fig5_late_yielding_p3.png")
    print(f"Wrote fig4 and fig5 to {args.fig_dir}", flush=True)


if __name__ == "__main__":
    main()
