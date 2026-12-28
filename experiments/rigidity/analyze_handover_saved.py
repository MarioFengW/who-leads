"""Part A: Dominance drift and Handover Authority Span from saved 3-seed evaluations.

Reads saved paired-seed episode JSONs from ``rpl-bimanual-chunk-commitment`` (pinned at
``main @ 1751b60`` and ``feat/sensing-ablation @ fcc2a6f``) without retraining or GPU use.

Outputs:
- ``experiments/rigidity/results/handover_saved_summary.json``
- ``experiments/rigidity/results/handover_saved_report.md``
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from who_leads.metrics.handover import (
    BootstrapCI,
    cell_bootstrap_ci,
    cells_array,
    handover_authority_span,
    handover_rates,
    paired_cell_bootstrap_ci,
)

SEEDS = (0, 1, 2)
MATRIX_ARMS = ("R0", "P_norm", "P_imp", "P_late", "C1", "C2v", "C3_imp", "C3_late")
MATRIX_CONDS = ("base", "impatient_150", "late_150")
CROSSPLAY_ARMS = ("R0", "two_mode", "varied", "varied250", "varied_hold")
OOD_ARMS = ("R0", "two_mode", "varied", "varied250")
SENSING_ARMS = ("varied250", "blind")


def _fmt_pp(ci: BootstrapCI, signed: bool = False) -> str:
    sign = "+" if signed else ""
    return f"{100 * ci.mean:{sign}.1f} [{100 * ci.lo:{sign}.1f}, {100 * ci.hi:{sign}.1f}]"


def _fmt_pct(val: float) -> str:
    return "nan" if np.isnan(val) else f"{100 * val:.1f}"


def _no_open_array(cells: list[list[dict]]) -> np.ndarray:
    rows = []
    for c in cells:
        ordered = sorted(c, key=lambda x: x["seed"])
        rows.append([float(e["success"] and e.get("handover") == "forced_pull") for e in ordered])
    return np.asarray(rows, dtype=float)


def _load_matrix(rpl_root: Path) -> dict:
    eval_dir = rpl_root / "final-project" / "runs" / "matrix" / "eval"
    out: dict = {}
    for arm in MATRIX_ARMS:
        out[arm] = {
            "learned": {c: [] for c in MATRIX_CONDS},
            "scripted": {c: [] for c in MATRIX_CONDS},
        }
        for r in SEEDS:
            for g in SEEDS:
                data = json.loads((eval_dir / f"{arm}_s{r}_g{g}.json").read_text(encoding="utf-8"))
                for c in MATRIX_CONDS:
                    out[arm]["learned"][c].append(data[c])
            data_sg = json.loads((eval_dir / f"{arm}_s{r}_gsg.json").read_text(encoding="utf-8"))
            for c in MATRIX_CONDS:
                out[arm]["scripted"][c].append(data_sg[c])
    return out


def _load_crossplay(rpl_root: Path) -> dict:
    cp_dir = rpl_root / "final-project-come-stay" / "runs" / "crossplay"
    merged: dict = {s: {} for s in SEEDS}
    for s in SEEDS:
        for f in sorted(cp_dir.glob(f"eval_r{s}*.json")):
            raw = json.loads(f.read_text(encoding="utf-8"))
            for arm, g_dict in raw.items():
                merged[s][arm] = {int(g): v for g, v in g_dict.items()}
    return merged


def _cp_cells(merged: dict, arm: str, cond: str, scope: str = "all") -> list[list[dict]]:
    cells = []
    for r in SEEDS:
        for g in SEEDS:
            if scope == "own" and r != g:
                continue
            if scope == "cross" and r == g:
                continue
            cells.append(merged[r][arm][g][cond])
    return cells


def _load_ood(rpl_root: Path) -> tuple[dict, list[dict]]:
    ood_dir = rpl_root / "final-project-come-stay" / "runs" / "ood"
    oracle = json.loads((ood_dir / "oracle.json").read_text(encoding="utf-8"))
    evals = [json.loads((ood_dir / f"eval_r{s}.json").read_text(encoding="utf-8")) for s in SEEDS]
    return oracle, evals


def _load_sensing(rpl_root: Path) -> dict:
    s_dir = rpl_root / "final-project-sensing" / "runs" / "sensing_ablation"
    conds = ("in_come", "in_stay", "come_then_stay", "stay_then_come", "delay200")
    out: dict = {arm: {c: [] for c in conds} for arm in SENSING_ARMS}
    for arm in SENSING_ARMS:
        for c in conds:
            for s in SEEDS:
                p = s_dir / arm / f"s{s}_{c}.json"
                out[arm][c].append(json.loads(p.read_text(encoding="utf-8")))
    return out


def _span_diff(
    pass_a: list[list[dict]],
    ass_a: list[list[dict]],
    pass_b: list[list[dict]],
    ass_b: list[list[dict]],
    n_boot: int,
) -> dict[str, BootstrapCI]:
    tk_a = cells_array(pass_a, "forced_pull") - cells_array(ass_a, "forced_pull")
    tk_b = cells_array(pass_b, "forced_pull") - cells_array(ass_b, "forced_pull")
    yd_a = cells_array(ass_a, "cooperative") - cells_array(pass_a, "cooperative")
    yd_b = cells_array(ass_b, "cooperative") - cells_array(pass_b, "cooperative")
    ra_a = 0.5 * (tk_a + yd_a)
    ra_b = 0.5 * (tk_b + yd_b)
    return {
        "takeover_span_diff": paired_cell_bootstrap_ci(tk_a, tk_b, n_boot=n_boot),
        "yield_span_diff": paired_cell_bootstrap_ci(yd_a, yd_b, n_boot=n_boot),
        "role_adaptation_span_diff": paired_cell_bootstrap_ci(ra_a, ra_b, n_boot=n_boot),
    }


def run_analysis(rpl_root: Path, out_dir: Path, n_boot: int = 10_000) -> dict:
    matrix = _load_matrix(rpl_root)
    crossplay = _load_crossplay(rpl_root)
    oracle, ood_evals = _load_ood(rpl_root)
    sensing = _load_sensing(rpl_root)

    # 1. Act 1: Dominance drift under practice (with vs without demo replay)
    act1_rows: dict = {}
    for partner_kind in ("learned", "scripted"):
        act1_rows[partner_kind] = {}
        for cond in MATRIX_CONDS:
            r0_cells = matrix["R0"][partner_kind][cond]
            r0_fp = cells_array(r0_cells, "forced_pull")
            r0_st = cells_array(r0_cells, "cooperative")
            r0_su = cells_array(r0_cells, "success")
            r0_no = _no_open_array(r0_cells)
            act1_rows[partner_kind][cond] = {}
            for arm in MATRIX_ARMS:
                cells = matrix[arm][partner_kind][cond]
                rates = handover_rates([e for c in cells for e in c])
                fp = cells_array(cells, "forced_pull")
                st = cells_array(cells, "cooperative")
                su = cells_array(cells, "success")
                no_open = _no_open_array(cells)
                act1_rows[partner_kind][cond][arm] = {
                    "rates": asdict(rates),
                    "no_open_cmd_ci": asdict(cell_bootstrap_ci(no_open, n_boot=n_boot)),
                    "no_open_cmd_minus_R0": asdict(
                        paired_cell_bootstrap_ci(r0_no, no_open, n_boot=n_boot)
                    ),
                    "forced_pull_ci": asdict(cell_bootstrap_ci(fp, n_boot=n_boot)),
                    "cooperative_ci": asdict(cell_bootstrap_ci(st, n_boot=n_boot)),
                    "success_ci": asdict(cell_bootstrap_ci(su, n_boot=n_boot)),
                    "forced_pull_minus_R0": asdict(
                        paired_cell_bootstrap_ci(r0_fp, fp, n_boot=n_boot)
                    ),
                    "cooperative_minus_R0": asdict(
                        paired_cell_bootstrap_ci(r0_st, st, n_boot=n_boot)
                    ),
                    "success_minus_R0": asdict(paired_cell_bootstrap_ci(r0_su, su, n_boot=n_boot)),
                }

    # 2. Act 2: Handover Authority Span against Learned Givers (stay vs come)
    cp_spans: dict = {}
    for scope in ("all", "own", "cross"):
        cp_spans[scope] = {}
        for arm in CROSSPLAY_ARMS:
            span = handover_authority_span(
                _cp_cells(crossplay, arm, "stay", scope),
                _cp_cells(crossplay, arm, "come", scope),
                n_boot=n_boot,
            )
            cp_spans[scope][arm] = asdict(span)

    cp_pairs = (
        ("R0", "varied250"),
        ("two_mode", "varied250"),
        ("R0", "varied"),
        ("varied250", "varied"),
    )
    cp_contrasts = {}
    for a, b in cp_pairs:
        diff = _span_diff(
            _cp_cells(crossplay, a, "stay", "all"),
            _cp_cells(crossplay, a, "come", "all"),
            _cp_cells(crossplay, b, "stay", "all"),
            _cp_cells(crossplay, b, "come", "all"),
            n_boot=n_boot,
        )
        cp_contrasts[f"{b}_minus_{a}"] = {k: asdict(v) for k, v in diff.items()}

    # 3. OOD static (in_stay vs in_come) & dynamic switch (come_then_stay vs stay_then_come)
    ood_spans: dict = {"static": {}, "switch": {}}
    for pair_name, (p_cond, a_cond) in (
        ("static", ("in_stay", "in_come")),
        ("switch", ("come_then_stay", "stay_then_come")),
    ):
        ood_spans[pair_name]["oracle"] = asdict(
            handover_authority_span([oracle[p_cond]], [oracle[a_cond]], n_boot=n_boot)
        )
        for arm in OOD_ARMS:
            p_cells = [e[arm][p_cond] for e in ood_evals]
            a_cells = [e[arm][a_cond] for e in ood_evals]
            span = handover_authority_span(p_cells, a_cells, n_boot=n_boot)
            ood_spans[pair_name][arm] = asdict(span)

    # 4. Sensing ablation (CPU-matched varied250 vs blind)
    sensing_spans: dict = {"static": {}, "switch": {}, "contrasts": {}}
    for pair_name, (p_cond, a_cond) in (
        ("static", ("in_stay", "in_come")),
        ("switch", ("come_then_stay", "stay_then_come")),
    ):
        for arm in SENSING_ARMS:
            span = handover_authority_span(
                sensing[arm][p_cond], sensing[arm][a_cond], n_boot=n_boot
            )
            sensing_spans[pair_name][arm] = asdict(span)
        diff = _span_diff(
            sensing["varied250"][p_cond],
            sensing["varied250"][a_cond],
            sensing["blind"][p_cond],
            sensing["blind"][a_cond],
            n_boot=n_boot,
        )
        sensing_spans["contrasts"][f"blind_minus_varied250_{pair_name}"] = {
            k: asdict(v) for k, v in diff.items()
        }

    summary = {
        "n_boot": n_boot,
        "act1_dominance_drift": act1_rows,
        "act2_learned_crossplay_span": cp_spans,
        "act2_learned_crossplay_contrasts": cp_contrasts,
        "ood_scripted_span": ood_spans,
        "sensing_ablation_span": sensing_spans,
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "handover_saved_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    report = _render_markdown(summary)
    (out_dir / "handover_saved_report.md").write_text(report, encoding="utf-8")
    return summary


def _ci_obj(d: dict) -> BootstrapCI:
    return BootstrapCI(mean=d["mean"], lo=d["lo"], hi=d["hi"])


def _render_span_table(title: str, rows: dict[str, dict]) -> list[str]:
    hdr = (
        "| Arm | Passive succ / forced / takes (%) | Assertive succ / coop / forced (%) "
        "| Takeover span (pp) | Yield span (pp) | Role-adapt span (pp) |"
    )
    lines = [
        f"### {title}",
        "",
        hdr,
        "|---|---:|---:|---:|---:|---:|",
    ]
    for arm, d in rows.items():
        p, a = d["passive"], d["assertive"]
        p_str = (
            f"{_fmt_pct(p['success'])} / {_fmt_pct(p['forced_pull'])} "
            f"/ {_fmt_pct(p['receiver_takes'])}"
        )
        a_str = (
            f"{_fmt_pct(a['success'])} / {_fmt_pct(a['cooperative'])} "
            f"/ {_fmt_pct(a['forced_pull'])}"
        )
        tk = _fmt_pp(_ci_obj(d["takeover_span"]), signed=True)
        yd = _fmt_pp(_ci_obj(d["yield_span"]), signed=True)
        ra = _fmt_pp(_ci_obj(d["role_adaptation_span"]), signed=True)
        lines.append(f"| `{arm}` | {p_str} | {a_str} | {tk} | {yd} | {ra} |")
    lines.append("")
    return lines


def _render_markdown(summary: dict) -> str:
    hdr1 = (
        "| Condition | Arm | Success (%) | No-open yank (%) | No-open - R0 (pp) "
        "| Strict coop (%) | Strict forced (%) | Strict forced - R0 (pp) |"
    )
    lines = [
        "# Form 1 (Rigid Authority): Handover Authority Span & Dominance Drift",
        "",
        "Computed from saved 3-seed paired evaluations of `rpl-bimanual-chunk-commitment` "
        "(pinned `main @ 1751b60`, `feat/sensing-ablation @ fcc2a6f`). All intervals are "
        "cell-stratified paired 95% percentile bootstrap intervals (10,000 resamples, seed 0).",
        "",
        "## 1. Dominance Drift under Practice (Act 1, Learned Givers 3x3 = 900 eps/cell)",
        "",
        "Two complementary takeover labels are shown: **No-open yank** (`handover == "
        "'forced_pull'`: receiver extracts bar while giver never commands open) and "
        "**Strict forced pull** (`handover_strict == 'forced_pull'`: bar leaves closed "
        "giver hand before opening).",
        "",
        hdr1,
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for cond in MATRIX_CONDS:
        for arm in MATRIX_ARMS:
            d = summary["act1_dominance_drift"]["learned"][cond][arm]
            r = d["rates"]
            no_open = 100.0 * d["no_open_cmd_ci"]["mean"]
            no_d = (
                _fmt_pp(_ci_obj(d["no_open_cmd_minus_R0"]), signed=True)
                if arm != "R0"
                else "0.0 (ref)"
            )
            fp_d = (
                _fmt_pp(_ci_obj(d["forced_pull_minus_R0"]), signed=True)
                if arm != "R0"
                else "0.0 (ref)"
            )
            lines.append(
                f"| `{cond}` | `{arm}` | {_fmt_pct(r['success'])} | {no_open:.1f} | {no_d} "
                f"| {_fmt_pct(r['cooperative'])} | {_fmt_pct(r['forced_pull'])} | {fp_d} |"
            )
    lines.append("")

    lines.append("## 2. Handover Authority Span (Passive vs Assertive Probes)")
    lines.append("")
    lines += _render_span_table(
        "Learned Givers Cross-Play (all 9 cells, n=900/probe): stay (passive) vs come (assertive)",
        summary["act2_learned_crossplay_span"]["all"],
    )
    lines += _render_span_table(
        "Learned Givers Cross-Seed Only (6 cross cells, n=600/probe): stay vs come",
        summary["act2_learned_crossplay_span"]["cross"],
    )
    lines.append("Paired span contrasts (all 9 cells, pp [95% CI]):")
    for k, d in summary["act2_learned_crossplay_contrasts"].items():
        lines.append(
            f"- `{k}`: takeover {_fmt_pp(_ci_obj(d['takeover_span_diff']), signed=True)}, "
            f"yield {_fmt_pp(_ci_obj(d['yield_span_diff']), signed=True)}, "
            f"role-adapt {_fmt_pp(_ci_obj(d['role_adaptation_span_diff']), signed=True)}"
        )
    lines.append("")

    lines += _render_span_table(
        "Scripted Static Probes (CUDA, 3 seeds x 100 = 300/probe): in_stay vs in_come",
        summary["ood_scripted_span"]["static"],
    )
    lines += _render_span_table(
        "Scripted Mid-Episode Switch Probes (CUDA, 300/probe): come_then_stay vs stay_then_come",
        summary["ood_scripted_span"]["switch"],
    )
    lines += _render_span_table(
        "Sensing Ablation — Static Probes (CPU-matched, 300/probe): in_stay vs in_come",
        summary["sensing_ablation_span"]["static"],
    )
    lines += _render_span_table(
        "Sensing Ablation — Switch Probes (CPU-matched, 300/probe): come_then_stay vs "
        "stay_then_come",
        summary["sensing_ablation_span"]["switch"],
    )
    lines.append(
        "Sensing ablation paired contrasts (`blind - varied250`, CPU-matched, pp [95% CI]):"
    )
    for k, d in summary["sensing_ablation_span"]["contrasts"].items():
        lines.append(
            f"- `{k}`: takeover {_fmt_pp(_ci_obj(d['takeover_span_diff']), signed=True)}, "
            f"yield {_fmt_pp(_ci_obj(d['yield_span_diff']), signed=True)}, "
            f"role-adapt {_fmt_pp(_ci_obj(d['role_adaptation_span_diff']), signed=True)}"
        )
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--rpl-root",
        type=Path,
        default=Path(__file__).resolve().parents[3],
        help="Directory containing final-project*, who-leads, etc.",
    )
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "results",
    )
    ap.add_argument("--n-boot", type=int, default=10_000)
    args = ap.parse_args()
    run_analysis(args.rpl_root, args.out_dir, n_boot=args.n_boot)
    print(f"Wrote report to {args.out_dir / 'handover_saved_report.md'}")


if __name__ == "__main__":
    main()
