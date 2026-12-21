"""Generate Form 1 (handover rigidity & authority span) figures from saved + CPU probe JSONs.

Run with ``final-project/.venv/Scripts/python.exe`` (matplotlib, CPU-only).
"""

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
    lo = m - 100.0 * ci["lo"]
    hi = 100.0 * ci["hi"] - m
    return m, max(0.0, lo), max(0.0, hi)


def plot_dominance_drift(saved: dict, out_path: Path) -> None:
    arms = ["R0", "P_norm", "P_imp", "P_late", "C1", "C2v", "C3_imp", "C3_late"]
    labels = [
        "R0",
        "P_norm\n(replay)",
        "P_imp\n(replay)",
        "P_late\n(replay)",
        "C1\n(extra)",
        "C2v\n(varied)",
        "C3_imp\n(no replay)",
        "C3_late\n(no replay)",
    ]
    colors = [
        "#4c566a",
        "#81a1c1",
        "#5e81ac",
        "#88c0d0",
        "#a3be8c",
        "#2e8b57",
        "#d08770",
        "#bf616a",
    ]

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.4), dpi=200)

    # Panel A: No-open yank rate on nominal (base) learned givers (dominance drift without replay)
    ax = axes[0]
    vals, los, his = [], [], []
    base_rows = saved["act1_dominance_drift"]["learned"]["base"]
    for a in arms:
        m, lo, hi = _err(base_rows[a]["no_open_cmd_ci"])
        vals.append(m)
        los.append(lo)
        his.append(hi)
    x = np.arange(len(arms))
    ax.bar(x, vals, yerr=[los, his], color=colors, capsize=3, edgecolor="black", linewidth=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylabel("No-open yank rate (%) [95% CI]")
    ax.set_title("A. Dominance drift on nominal giver (no open cmd)")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.set_ylim(0, max(vals) + 8)

    # Panel B: Impatient gain vs Late raw success trade-off
    ax = axes[1]
    imp_rows = saved["act1_dominance_drift"]["learned"]["impatient_150"]
    late_rows = saved["act1_dominance_drift"]["learned"]["late_150"]
    for i, a in enumerate(arms):
        m1, lo1, hi1 = _err(imp_rows[a]["success_ci"])
        m2, lo2, hi2 = _err(late_rows[a]["success_ci"])
        ax.errorbar(
            m1,
            m2,
            xerr=[[lo1], [hi1]],
            yerr=[[lo2], [hi2]],
            fmt="o",
            color=colors[i],
            markersize=7,
            capsize=3,
        )
        dx = 0.8 if a != "C3_imp" else -4.5
        dy = 0.7 if a not in ("P_late", "C1") else -1.5
        ax.annotate(a, (m1 + dx, m2 + dy), fontsize=8)
    ax.set_xlabel("Impatient giver success (%)")
    ax.set_ylabel("Late giver success (%)")
    ax.set_title("B. Stubborn partner trade-off (learned givers 3x3)")
    ax.grid(True, linestyle="--", alpha=0.35)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_authority_span(saved: dict, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.5), dpi=200)

    # Panel A: Learned givers cross-play (stay vs come, 9 cells = 900 eps/probe)
    ax = axes[0]
    arms = ["R0", "two_mode", "varied", "varied250", "varied_hold"]
    arm_labels = [
        "R0\n(fixed)",
        "two_mode\n(250)",
        "varied\n(400)",
        "varied250\n(250)",
        "varied+hold\n(400)",
    ]
    x = np.arange(len(arms))
    w = 0.26
    series = [
        ("takeover_span", "Takeover span", "#d08770"),
        ("yield_span", "Yield span", "#5e81ac"),
        ("role_adaptation_span", "Role-adapt span", "#2e8b57"),
    ]
    cp_all = saved["act2_learned_crossplay_span"]["all"]
    for j, (key, label, col) in enumerate(series):
        ms, los, his = [], [], []
        for a in arms:
            m, lo, hi = _err(cp_all[a][key])
            ms.append(m)
            los.append(lo)
            his.append(hi)
        ax.bar(
            x + (j - 1) * w,
            ms,
            width=w,
            yerr=[los, his],
            label=label,
            color=col,
            capsize=2.5,
            edgecolor="black",
            linewidth=0.5,
        )
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(arm_labels, fontsize=8.5)
    ax.set_ylabel("Authority span (pp) [95% CI]")
    ax.set_title("A. Learned givers cross-play (stay vs come, n=900)")
    ax.set_ylim(-15, 85)
    ax.legend(fontsize=8, loc="upper left")
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    # Panel B: Switch probes & sensing ablation (come_then_stay vs stay_then_come)
    ax = axes[1]
    groups = [
        ("R0\n(CUDA)", saved["ood_scripted_span"]["switch"]["R0"]),
        ("two_mode\n(CUDA)", saved["ood_scripted_span"]["switch"]["two_mode"]),
        ("varied250\n(CUDA)", saved["ood_scripted_span"]["switch"]["varied250"]),
        ("varied250\n(CPU ref)", saved["sensing_ablation_span"]["switch"]["varied250"]),
        ("blind\n(CPU)", saved["sensing_ablation_span"]["switch"]["blind"]),
    ]
    x2 = np.arange(len(groups))
    for j, (key, label, col) in enumerate(series):
        ms, los, his = [], [], []
        for _, d in groups:
            m, lo, hi = _err(d[key])
            ms.append(m)
            los.append(lo)
            his.append(hi)
        ax.bar(
            x2 + (j - 1) * w,
            ms,
            width=w,
            yerr=[los, his],
            label=label,
            color=col,
            capsize=2.5,
            edgecolor="black",
            linewidth=0.5,
        )
    ax.axhline(0, color="black", linewidth=0.8)
    ax.axvline(2.5, color="gray", linestyle=":", linewidth=1.0)
    ax.set_xticks(x2)
    ax.set_xticklabels([g[0] for g in groups], fontsize=8.5)
    ax.set_ylabel("Authority span (pp) [95% CI]")
    ax.set_title("B. Mid-episode switch probes & sensing ablation (n=300)")
    ax.set_ylim(-25, 85)
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_switch_probes(probe_summary: dict, out_path: Path) -> None:
    arms = ["oracle", "R0", "two_mode", "varied250", "blind"]
    colors = {
        "oracle": "#2e3440",
        "R0": "#bf616a",
        "two_mode": "#ebcb8b",
        "varied250": "#2e8b57",
        "blind": "#5e81ac",
    }

    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.3), dpi=200)

    # Panel A: Causal response rates (takeover vs yield)
    ax = axes[0]
    x = np.arange(len(arms))
    w = 0.36
    for j, (pkey, label, col) in enumerate(
        [
            ("takeover_come_to_stay", "Takeover (come->stay)", "#d08770"),
            ("yield_stay_to_come", "Yield (stay->come)", "#5e81ac"),
        ]
    ):
        ms, los, his = [], [], []
        for a in arms:
            m, lo, hi = _err(probe_summary["arms"][a][pkey]["response_rate"])
            ms.append(m)
            los.append(lo)
            his.append(hi)
        ax.bar(
            x + (j - 0.5) * w,
            ms,
            width=w,
            yerr=[los, his],
            label=label,
            color=col,
            capsize=2.5,
            edgecolor="black",
            linewidth=0.5,
        )
    ax.set_xticks(x)
    ax.set_xticklabels(arms, fontsize=8.5)
    ax.set_ylabel("Causal response rate (%) [95% CI]")
    ax.set_title("A. Mid-episode causal response rate")
    ax.set_ylim(0, 110)
    ax.legend(fontsize=8)
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    # Panel B & C: Mean counterfactual signed delta_x(t) after switch_step
    for idx, (pkey, title) in enumerate(
        [
            ("takeover_come_to_stay", "B. Takeover trace: +(x_switch - x_come)"),
            ("yield_stay_to_come", "C. Yield trace: -(x_switch - x_stay)"),
        ]
    ):
        ax = axes[idx + 1]
        for a in arms:
            tr = probe_summary["arms"][a][pkey]["mean_delta_trace"]
            y = np.asarray([np.nan if v is None else 100.0 * float(v) for v in tr])
            t = np.arange(len(y))
            ls = "--" if a == "oracle" else "-"
            ax.plot(t, y, label=a, color=colors[a], linestyle=ls, linewidth=1.8)
        ax.axhline(1.5, color="gray", linestyle=":", linewidth=1.0, label="1.5 cm threshold")
        ax.axhline(0.0, color="black", linewidth=0.6)
        ax.set_xlabel("Steps after giver switch")
        ax.set_ylabel("Signed receiver EE shift (cm)")
        ax.set_title(title)
        ax.grid(True, linestyle="--", alpha=0.35)
        if idx == 0:
            ax.legend(fontsize=7.5, loc="upper left")

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_state_cov_factorial(sc: dict, out_path: Path) -> None:
    arms = ["R0", "state_cov250", "two_mode", "varied250"]
    arm_labels = [
        "R0\n(fixed init,\nnarrow)",
        "state_cov250\n(fixed init,\nwide 3D)",
        "two_mode\n(2-mode init,\nnarrow)",
        "varied250\n(varied init,\nwide 3D)",
    ]
    arm_colors = {
        "R0": "#bf616a",
        "state_cov250": "#d08770",
        "two_mode": "#ebcb8b",
        "varied250": "#2e8b57",
    }

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.7), dpi=200)

    # Panel A: Orthogonal spatial shifts vs partner-initiative shifts (OOD, n=300)
    ax = axes[0]
    conds = ["dy_p05", "dy_m05", "in_come", "in_stay", "come_then_stay", "stay_then_come"]
    clabels = ["dy +5cm", "dy -5cm", "come", "stay", "come->stay", "stay->come"]
    x = np.arange(len(conds))
    w = 0.19
    for j, a in enumerate(arms):
        ms, los, his = [], [], []
        for c in conds:
            m, lo, hi = _err(sc["ood_rates"][a][c]["success"])
            ms.append(m)
            los.append(lo)
            his.append(hi)
        ax.bar(
            x + (j - 1.5) * w,
            ms,
            width=w,
            yerr=[los, his],
            label=a,
            color=arm_colors[a],
            capsize=2.0,
            edgecolor="black",
            linewidth=0.5,
        )
    ax.axvline(1.5, color="gray", linestyle=":", linewidth=1.1)
    ax.text(0.5, 103, "Spatial shift", ha="center", fontsize=8, color="#4c566a")
    ax.text(3.5, 103, "Partner initiative / switch", ha="center", fontsize=8, color="#4c566a")
    ax.set_xticks(x)
    ax.set_xticklabels(clabels, fontsize=8.5)
    ax.set_ylabel("Success rate (%) [95% CI]")
    ax.set_title("A. OvercookedV2 control: spatial vs initiative shifts (n=300)")
    ax.set_ylim(0, 112)
    ax.legend(fontsize=8, loc="lower left", ncol=2)
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    # Panel B: 2x2 factorial Role-Adaptation Span (learned cross-play & switch probes)
    ax = axes[1]
    x2 = np.arange(len(arms))
    w2 = 0.28
    for j, (label, col, getter) in enumerate(
        [
            (
                "Learned cross-play (n=900)",
                "#2e8b57",
                lambda a: sc["learned_crossplay_span"][a]["all"]["role_adaptation_span"],
            ),
            (
                "Learned cross-seed (n=600)",
                "#88c0d0",
                lambda a: sc["learned_crossplay_span"][a]["cross"]["role_adaptation_span"],
            ),
            (
                "Mid-episode switch (n=300)",
                "#5e81ac",
                lambda a: sc["ood_switch_span"][a]["role_adaptation_span"],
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
            label=label,
            color=col,
            capsize=2.5,
            edgecolor="black",
            linewidth=0.5,
        )
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xticks(x2)
    ax.set_xticklabels(arm_labels, fontsize=8)
    ax.set_ylabel("Role-adaptation span (pp) [95% CI]")
    ax.set_title("B. 2x2 factorial: state coverage vs initiative variety (250 demos)")
    ax.set_ylim(-10, 82)
    ax.legend(fontsize=8, loc="upper left")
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

    saved_path = args.results_dir / "handover_saved_summary.json"
    saved = json.loads(saved_path.read_text(encoding="utf-8"))
    plot_dominance_drift(saved, args.fig_dir / "fig1_dominance_drift.png")
    plot_authority_span(saved, args.fig_dir / "fig2_authority_span.png")

    probe_path = args.results_dir / "switch_probes" / "switch_probes_summary.json"
    written = 2
    if probe_path.exists():
        probe = json.loads(probe_path.read_text(encoding="utf-8"))
        plot_switch_probes(probe, args.fig_dir / "fig3_switch_yield_latency.png")
        written += 1
    sc_path = args.results_dir / "state_cov250" / "state_cov_summary.json"
    if sc_path.exists():
        sc = json.loads(sc_path.read_text(encoding="utf-8"))
        plot_state_cov_factorial(sc, args.fig_dir / "fig4_state_cov_factorial.png")
        written += 1
    print(f"Wrote {written} figures to {args.fig_dir}")


if __name__ == "__main__":
    main()
