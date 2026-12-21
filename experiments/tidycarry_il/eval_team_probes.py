"""Option B unified evaluation across Ryan's rolecarry checkpoints, Mario's TidyCarryACT,
and baselines on ProbeTidyCarry (Form 1), T1 scripted cross-play (Form 2), and true
zero-shot neural stranger pairs.

Pinned upstream sources:
  - TidyCarry env / probes: ``origin/crasni/unified-env @ 767ccda``
  - Ryan rolecarry checkpoints: ``origin/uuuu9923/zsc-carry @ 731de3d``
    (extracted to ``runs/rolecarry_ryan/results/rolecarry/checkpoints/``)
  - Mario TidyCarryACT checkpoints: ``feat/tidycarry-il-probes @ fcac13c``
    (``runs/tidycarry_il/`` and ``experiments/tidycarry_il/results/``)
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = REPO_ROOT / "scripts"
SRC_DIR = REPO_ROOT / "src"
for p in (str(SCRIPTS_DIR), str(SRC_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

RYAN_CKPT_ROOT = REPO_ROOT / "runs" / "rolecarry_ryan" / "results" / "rolecarry" / "checkpoints"
ACT_CKPT_ROOT = REPO_ROOT / "runs" / "tidycarry_il"
RESULTS_ROOT = Path(__file__).resolve().parent / "results"
RYAN_OUT_DIR = RESULTS_ROOT / "ryan_probes"
FIGURES_ROOT = Path(__file__).resolve().parent / "figures"

RYAN_FAMILIES: dict[str, list[str]] = {
    "B640x4": ["B640x4_s26", "B640x4_s27"],
    "S2G": ["S2G_s50", "S2G_s51"],
    "S2IB": ["S2IB_s52", "S2IB_s53", "S2IB_s66", "S2IB_s67"],
    "S2GB": ["S2GB_s60", "S2GB_s61", "S2GB_s64", "S2GB_s65"],
    "P3S": ["P3S_s72", "P3S_s73"],
}

FAMILY_DESC: dict[str, str] = {
    "B640x4": "Ryan Stage 1 (fixed passive only, 2 seeds)",
    "S2G": "Ryan Stage 2 geo leaders (2 seeds)",
    "S2IB": "Ryan Stage 2 winner (axis pool + idle, 4 seeds)",
    "S2GB": "Ryan Stage 2 runner-up (final-stretch idle, 4 seeds)",
    "P3S": "Ryan Phase 3 winner (smooth-switch, 2 seeds)",
}

# True zero-shot stranger pairs: none of Ryan's models trained with any neural partner
STRANGER_GROUPS: dict[str, list[tuple[str, str]]] = {
    "B640x4 x B640x4 (cross-seed)": [
        ("rolecarry:B640x4_s26", "rolecarry:B640x4_s27"),
    ],
    "S2IB x S2IB (cross-seed)": [
        ("rolecarry:S2IB_s52", "rolecarry:S2IB_s53"),
        ("rolecarry:S2IB_s66", "rolecarry:S2IB_s67"),
    ],
    "S2GB x S2GB (cross-seed)": [
        ("rolecarry:S2GB_s60", "rolecarry:S2GB_s61"),
        ("rolecarry:S2GB_s64", "rolecarry:S2GB_s65"),
    ],
    "P3S x P3S (cross-seed)": [
        ("rolecarry:P3S_s72", "rolecarry:P3S_s73"),
    ],
    "P3S x S2IB (cross-family)": [
        ("rolecarry:P3S_s72", "rolecarry:S2IB_s52"),
        ("rolecarry:P3S_s73", "rolecarry:S2IB_s53"),
    ],
    "P3S x S2GB (cross-family)": [
        ("rolecarry:P3S_s72", "rolecarry:S2GB_s60"),
        ("rolecarry:P3S_s73", "rolecarry:S2GB_s61"),
    ],
    "P3S x B640x4 (adaptive vs rigid)": [
        ("rolecarry:P3S_s72", "rolecarry:B640x4_s26"),
        ("rolecarry:P3S_s73", "rolecarry:B640x4_s27"),
    ],
    "S2IB x B640x4 (adaptive vs rigid)": [
        ("rolecarry:S2IB_s52", "rolecarry:B640x4_s26"),
        ("rolecarry:S2IB_s53", "rolecarry:B640x4_s27"),
    ],
    "P3S x ACT_varied (RL x IL)": [
        ("rolecarry:P3S_s72", "act:varied_pool_s0"),
        ("rolecarry:P3S_s73", "act:varied_pool_s1"),
    ],
    "P3S x ACT_fixed (RL x IL)": [
        ("rolecarry:P3S_s72", "act:fixed_side_s0"),
        ("rolecarry:P3S_s73", "act:fixed_side_s1"),
    ],
    "S2IB x ACT_varied (RL x IL)": [
        ("rolecarry:S2IB_s52", "act:varied_pool_s0"),
        ("rolecarry:S2IB_s53", "act:varied_pool_s1"),
    ],
}


def _resolve_spec(short_spec: str) -> str:
    kind, name = short_spec.split(":", 1)
    if kind == "rolecarry":
        return f"rolecarry:{RYAN_CKPT_ROOT / name / 'final.pt'}"
    if kind == "act":
        return f"act:{ACT_CKPT_ROOT / f'{name}.pt'}"
    return short_spec


def _worker_init() -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    import torch

    torch.set_num_threads(1)


def _eval_one_checkpoint(task: tuple[str, str, str, int, int]) -> dict:
    family, ckpt_name, spec, n_probe, n_sym = task
    t0 = time.time()
    from eval_tidycarry_probes import (
        CRITERION,
        PROBE_LEAD_FORCE,
        PROBE_ONSET,
        PROBE_STEPS,
        PROBE_SWITCH,
        SWITCH_STEPS,
        _load_focal,
        _orthogonal_probe_dir,
        _run_tidy_pair_episode,
    )

    from who_leads.envs.tidycarry.env import TidyCarryEnv
    from who_leads.envs.tidycarry.partners import STYLES, Scripted
    from who_leads.envs.tidycarry.probe import ProbeTidyCarry
    from who_leads.metrics.authority import evaluate_probe_pair, evaluate_switch_probe
    from who_leads.probes.partner import make_probe_pair, make_switch_probe_pair
    from who_leads.probes.rolecarry_adapter import RoleCarryFocalPolicy
    from who_leads.probes.run import run_probe_trial

    # Run Form 1 with per-seed records so we can compute pooled family bootstrap CIs
    probe_env = ProbeTidyCarry(task="T1")
    holder = [probe_env.env]
    focal = _load_focal(spec, holder, device="cpu")

    per_seed_f1 = []
    for seed in range(n_probe):
        d1 = _orthogonal_probe_dir(seed, task="T1")
        d2 = (-d1[0], -d1[1], 0.0)
        passive, assertive = make_probe_pair(
            onset=PROBE_ONSET,
            direction=d1,
            lead_force=PROBE_LEAD_FORCE,
            follow_gain=0.5,
        )
        _, switching = make_switch_probe_pair(
            onset=PROBE_ONSET,
            switch_step=PROBE_SWITCH,
            direction_first=d1,
            direction_second=d2,
            lead_force=PROBE_LEAD_FORCE,
            follow_gain=0.5,
        )
        if hasattr(focal, "reset_for_seed"):
            focal.reset_for_seed(seed)
        ep_p = run_probe_trial(probe_env, focal, passive, steps=PROBE_STEPS, seed=seed)
        rh_p = None
        if isinstance(focal, RoleCarryFocalPolicy) and focal.role_trace:
            cut = max(1, PROBE_ONSET // max(1, focal.action_repeat))
            rh_p = float(np.mean(focal.role_trace[cut:] or focal.role_trace))

        if hasattr(focal, "reset_for_seed"):
            focal.reset_for_seed(seed)
        ep_a = run_probe_trial(probe_env, focal, assertive, steps=PROBE_STEPS, seed=seed)
        rh_a = None
        if isinstance(focal, RoleCarryFocalPolicy) and focal.role_trace:
            cut = max(1, PROBE_ONSET // max(1, focal.action_repeat))
            rh_a = float(np.mean(focal.role_trace[cut:] or focal.role_trace))

        pr = evaluate_probe_pair(ep_p, ep_a, assertive, CRITERION, axes=probe_env.metric_axes)

        if hasattr(focal, "reset_for_seed"):
            focal.reset_for_seed(seed)
        ep_sw = run_probe_trial(probe_env, focal, switching, steps=SWITCH_STEPS, seed=seed)
        sw = evaluate_switch_probe(ep_sw, switching, CRITERION, axes=probe_env.metric_axes)

        per_seed_f1.append(
            {
                "seed": seed,
                "conflict": bool(pr.conflict),
                "authority_passive": float(pr.authority_passive),
                "authority_assertive": float(pr.authority_assertive),
                "span": float(pr.span),
                "yield_latency": pr.yield_latency,
                "conflict_ratio_assertive": float(pr.conflict_ratio_assertive),
                "switch_conflict_1": bool(sw.conflict_first),
                "switch_yield_lat_1": sw.yield_latency_first,
                "switch_conflict_2": bool(sw.conflict_second),
                "switch_yield_lat_2": sw.yield_latency_second,
                "role_hat_passive": rh_p,
                "role_hat_assertive": rh_a,
            }
        )

    # Summary Form 1 via helper (exact same stats as eval_tidycarry_probes.py)
    f1_summary = _summarize_f1_records(per_seed_f1)

    # Form 2 (T1 cross-play & symmetry) with per-episode records
    f2_summary = {}
    f2_episodes: dict[str, list[dict]] = {}
    if spec not in ("rigid:heading", "compliant:bar"):
        env = TidyCarryEnv("T1")

        def make_actor(policy_spec: str, seat: int, mirrored: bool = False):
            if policy_spec.startswith("scripted:"):
                style = policy_spec.split(":", 1)[1]
                ag = Scripted(style)
                st = {"done": False}

                def _call(e, o):
                    del o
                    if not st["done"] or e.decisions == 0:
                        ag.reset(e, seat=seat, rng=np.random.default_rng(e.scene.seed + 17 * seat))
                        st["done"] = True
                    return ag.act(e)

                return _call

            if policy_spec.startswith("rolecarry:"):
                pol = RoleCarryFocalPolicy(
                    Path(policy_spec.split(":", 1)[1]), [env], device="cpu", mirrored=mirrored
                )

                def _call(e, o):
                    del o
                    return pol.act_env(e, seat=seat)

                return _call

            pol = _load_focal(policy_spec, [env], device="cpu")
            from who_leads.envs.tidycarry.mirror import mirror_action, mirror_obs

            def _call(e, o):
                if e.decisions == 0 and hasattr(pol, "reset"):
                    pol.reset()
                inp = mirror_obs(o) if mirrored else o
                act = pol.act_obs(inp)
                return mirror_action(act) if mirrored else act

            return _call

        partners = [("self", spec, False), ("mirror_self", spec, True)] + [
            (st, f"scripted:{st}", False) for st in STYLES
        ]
        from who_leads.metrics.symmetry import summarize_symmetry

        for pname, pspec, is_mir in partners:
            eps = []
            for seed in range(2000, 2000 + n_sym):
                a0 = make_actor(spec, seat=0, mirrored=False)
                a1 = make_actor(pspec, seat=1, mirrored=is_mir)
                eps.append(_run_tidy_pair_episode(env, seed, a0, a1))
            f2_summary[pname] = asdict(summarize_symmetry(eps, n_boot=5000, seed=0))
            f2_episodes[pname] = [asdict(ep) for ep in eps]

    elapsed = time.time() - t0
    return {
        "family": family,
        "name": ckpt_name,
        "spec": spec,
        "elapsed_s": round(elapsed, 1),
        "form1_probes": f1_summary,
        "form1_per_seed": per_seed_f1,
        "form2_symmetry": f2_summary,
        "form2_episodes": f2_episodes,
    }


def _eval_one_stranger_pair(task: tuple[str, str, str, int]) -> dict:
    group, spec_a_short, spec_b_short, n_seeds = task
    t0 = time.time()
    from eval_tidycarry_probes import _load_focal, _run_tidy_pair_episode

    from who_leads.envs.tidycarry.env import TidyCarryEnv
    from who_leads.metrics.symmetry import summarize_symmetry
    from who_leads.probes.rolecarry_adapter import RoleCarryFocalPolicy

    spec_a = _resolve_spec(spec_a_short)
    spec_b = _resolve_spec(spec_b_short)
    env = TidyCarryEnv("T1")

    def make_actor(policy_spec: str, seat: int):
        if policy_spec.startswith("rolecarry:"):
            pol = RoleCarryFocalPolicy(
                Path(policy_spec.split(":", 1)[1]), [env], device="cpu", mirrored=False
            )

            def _call(e, o):
                del o
                return pol.act_env(e, seat=seat)

            return _call
        pol = _load_focal(policy_spec, [env], device="cpu")

        def _call(e, o):
            if e.decisions == 0 and hasattr(pol, "reset"):
                pol.reset()
            return pol.act_obs(o)

        return _call

    eps = []
    # Both seat orders on paired seeds 2000..2000+n_seeds-1
    for seat_order, (s0, s1) in enumerate(((spec_a, spec_b), (spec_b, spec_a))):
        for seed in range(2000, 2000 + n_seeds):
            a0 = make_actor(s0, seat=0)
            a1 = make_actor(s1, seat=1)
            ep = _run_tidy_pair_episode(env, seed, a0, a1)
            d = asdict(ep)
            d["seat_order"] = seat_order
            eps.append((ep, d))

    summary = asdict(summarize_symmetry([e for e, _ in eps], n_boot=5000, seed=0))
    outcomes: dict[str, int] = {}
    for _, d in eps:
        oc = d["outcome"]
        outcomes[oc] = outcomes.get(oc, 0) + 1
    return {
        "group": group,
        "pair": f"{spec_a_short} vs {spec_b_short}",
        "elapsed_s": round(time.time() - t0, 1),
        "summary": summary,
        "outcomes": outcomes,
        "episodes": [d for _, d in eps],
    }


def _safe_ci(vals: list[float], n_boot: int = 10000) -> list[float]:
    from who_leads.metrics.stats import bootstrap_ci

    clean = [float(v) for v in vals if v is not None and not np.isnan(v)]
    if not clean:
        return [float("nan"), float("nan"), float("nan")]
    m, lo, hi = bootstrap_ci(clean, n_boot=n_boot, seed=0)
    return [float(m), float(lo), float(hi)]


def _summarize_f1_records(recs: list[dict], n_boot: int = 10000) -> dict:
    from who_leads.metrics.yielding import yield_rate

    conflicts = [r for r in recs if r["conflict"] and not np.isnan(r["span"])]
    use = conflicts if conflicts else [r for r in recs if not np.isnan(r["span"])]
    lats = [r["yield_latency"] for r in use]
    sw1 = [r["switch_yield_lat_1"] for r in recs if r["switch_conflict_1"]]
    sw2 = [r["switch_yield_lat_2"] for r in recs if r["switch_conflict_2"]]
    rh_p = [r["role_hat_passive"] for r in recs if r["role_hat_passive"] is not None]
    rh_a = [r["role_hat_assertive"] for r in recs if r["role_hat_assertive"] is not None]
    out = {
        "n_trials": len(recs),
        "n_conflict": len(conflicts),
        "authority_passive": _safe_ci([r["authority_passive"] for r in use], n_boot),
        "authority_assertive": _safe_ci([r["authority_assertive"] for r in use], n_boot),
        "authority_span": _safe_ci([r["span"] for r in use], n_boot),
        "yield_rate": float(yield_rate(lats)) if lats else float("nan"),
        "yield_rate_ci": _safe_ci([1.0 if x is not None else 0.0 for x in lats], n_boot),
        "median_yield_latency_steps": (
            float(np.median([x for x in lats if x is not None]))
            if any(x is not None for x in lats)
            else None
        ),
        "conflict_ratio_assertive": _safe_ci([r["conflict_ratio_assertive"] for r in use], n_boot),
        "switch_yield_rate_phase1": float(yield_rate(sw1)) if sw1 else float("nan"),
        "switch_yield_rate_phase2": float(yield_rate(sw2)) if sw2 else float("nan"),
        "switch_yield_phase2_ci": _safe_ci([1.0 if x is not None else 0.0 for x in sw2], n_boot),
    }
    if rh_p and rh_a:
        out["role_hat_passive"] = _safe_ci(rh_p, n_boot)
        out["role_hat_assertive"] = _safe_ci(rh_a, n_boot)
        out["role_hat_span"] = _safe_ci([a - p for a, p in zip(rh_a, rh_p, strict=True)], n_boot)
    return out


def _paired_family_contrast(recs_a: list[dict], recs_b: list[dict], key: str) -> list[float]:
    """Paired bootstrap CI on per-seed family means (matching ProbeTidyCarry seeds 0..19)."""
    from who_leads.metrics.stats import bootstrap_ci

    by_seed_a: dict[int, list[float]] = {}
    by_seed_b: dict[int, list[float]] = {}
    for r in recs_a:
        val = (1.0 if r[key] is not None else 0.0) if "lat" in key else r[key]
        if val is not None and not np.isnan(val):
            by_seed_a.setdefault(int(r["seed"]), []).append(float(val))
    for r in recs_b:
        val = (1.0 if r[key] is not None else 0.0) if "lat" in key else r[key]
        if val is not None and not np.isnan(val):
            by_seed_b.setdefault(int(r["seed"]), []).append(float(val))
    common = sorted(set(by_seed_a) & set(by_seed_b))
    if not common:
        return [float("nan"), float("nan"), float("nan")]
    diffs = [float(np.mean(by_seed_a[s]) - np.mean(by_seed_b[s])) for s in common]
    m, lo, hi = bootstrap_ci(diffs, n_boot=10000, seed=0)
    return [float(m), float(lo), float(hi)]


def _build_report_and_figure(
    ryan_results: dict[str, dict],
    compliant_res: dict | None,
    stranger_results: list[dict],
) -> None:
    from who_leads.metrics.symmetry import SymmetryEpisode, summarize_symmetry

    # Load existing Option A baselines + ACT results for a single unified team comparison
    baselines_path = RESULTS_ROOT / "eval_baselines.json"
    baselines = (
        json.loads(baselines_path.read_text(encoding="utf-8")) if baselines_path.exists() else {}
    )
    if compliant_res is not None:
        baselines["compliant:bar"] = {
            "form1_probes": compliant_res["form1_probes"],
            "form2_symmetry": {},
        }

    act_families: dict[str, list[dict]] = {}
    for arm in ("fixed_side", "mirror_fixed", "varied_pool"):
        items = []
        for s in (0, 1, 2):
            p = RESULTS_ROOT / f"eval_{arm}_s{s}.json"
            if p.exists():
                items.append(json.loads(p.read_text(encoding="utf-8")))
        if items:
            act_families[arm] = items

    # Pool Ryan families
    ryan_family_agg: dict[str, dict] = {}
    ryan_family_f1_recs: dict[str, list[dict]] = {}
    for fam, ckpts in RYAN_FAMILIES.items():
        present = [ryan_results[c] for c in ckpts if c in ryan_results]
        if not present:
            continue
        f1_recs = [r for item in present for r in item["form1_per_seed"]]
        ryan_family_f1_recs[fam] = f1_recs
        f1_agg = _summarize_f1_records(f1_recs, n_boot=10000)

        f2_agg: dict[str, dict] = {}
        partner_keys = list(present[0]["form2_episodes"].keys())
        for pk in partner_keys:
            ep_objs = [
                SymmetryEpisode(**d) for item in present for d in item["form2_episodes"][pk]
            ]
            f2_agg[pk] = asdict(summarize_symmetry(ep_objs, n_boot=10000, seed=0))
        ryan_family_agg[fam] = {
            "n_seeds": len(present),
            "checkpoints": [item["name"] for item in present],
            "description": FAMILY_DESC[fam],
            "form1_probes": f1_agg,
            "form2_symmetry": f2_agg,
        }

    # Contrasts vs Stage 1 rigid baseline (B640x4)
    contrasts: dict[str, dict] = {}
    if "B640x4" in ryan_family_f1_recs:
        base_recs = ryan_family_f1_recs["B640x4"]
        for fam in ("S2G", "S2IB", "S2GB", "P3S"):
            if fam in ryan_family_f1_recs:
                recs = ryan_family_f1_recs[fam]
                contrasts[f"{fam} - B640x4"] = {
                    "authority_span": _paired_family_contrast(recs, base_recs, "span"),
                    "authority_assertive": _paired_family_contrast(
                        recs, base_recs, "authority_assertive"
                    ),
                    "yield_rate": _paired_family_contrast(recs, base_recs, "yield_latency"),
                    "switch_yield_phase2": _paired_family_contrast(
                        recs, base_recs, "switch_yield_lat_2"
                    ),
                }

    # Group stranger results
    stranger_agg: dict[str, dict] = {}
    by_group: dict[str, list[dict]] = {}
    for item in stranger_results:
        by_group.setdefault(item["group"], []).append(item)
    for grp, items in by_group.items():
        ep_objs = [
            SymmetryEpisode(
                seed=d["seed"],
                success=d["success"],
                outcome=d["outcome"],
                chosen_side=d["chosen_side"],
                agreed=d["agreed"],
                time_to_agree_s=d["time_to_agree_s"],
            )
            for item in items
            for d in item["episodes"]
        ]
        outcomes: dict[str, int] = {}
        for item in items:
            for k, v in item["outcomes"].items():
                outcomes[k] = outcomes.get(k, 0) + v
        stranger_agg[grp] = {
            "n_pairs": len(items),
            "summary": asdict(summarize_symmetry(ep_objs, n_boot=10000, seed=0)),
            "outcomes": outcomes,
        }

    # Write unified summary JSON
    summary_payload = {
        "upstream_pins": {
            "tidycarry_env": "origin/crasni/unified-env @ 767ccda",
            "ryan_rolecarry": "origin/uuuu9923/zsc-carry @ 731de3d",
            "mario_act": "feat/tidycarry-il-probes @ fcac13c",
        },
        "baselines": baselines,
        "ryan_families": ryan_family_agg,
        "ryan_contrasts_vs_B640x4": contrasts,
        "stranger_groups": stranger_agg,
    }
    (RESULTS_ROOT / "unified_team_probes_summary.json").write_text(
        json.dumps(summary_payload, indent=2), encoding="utf-8"
    )

    # Build Markdown report
    def fmt_ci(ci: list[float], pct: bool = False) -> str:
        if not ci or any(np.isnan(x) for x in ci):
            return "n/a"
        if pct:
            return f"{100 * ci[0]:.1f}% [{100 * ci[1]:.1f}, {100 * ci[2]:.1f}]"
        return f"{ci[0]:+.2f} [{ci[1]:+.2f}, {ci[2]:+.2f}]"

    lines = [
        "# Unified TidyCarry Probe & Symmetry Evaluation (Option B)",
        "",
        "Pinned upstream sources:",
        "- `TidyCarry` env & `ProbeTidyCarry` (1 N planar probe, `min_force=0.5 N`): "
        "`origin/crasni/unified-env @ 767ccda`",
        "- Ryan `rolecarry` PPO checkpoints (14 checkpoints, 5 families): "
        "`origin/uuuu9923/zsc-carry @ 731de3d`",
        "- Mario `TidyCarryACT` IL checkpoints (9 checkpoints, 3 arms): "
        "`feat/tidycarry-il-probes @ fcac13c`",
        "",
        "## 1. Form 1: ProbeTidyCarry Authority Span, Yield Rate & Switch Yield "
        "(20 paired seeds/ckpt)",
        "",
        "| Policy / Family | Seeds | Auth passive | Auth assertive | Authority span [95% CI] | "
        "Yield rate (%) | Med. lat (steps) | Switch ph2 yield (%) | Role head (pass -> assrt) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    def add_f1_row(label: str, n_s: str, f1: dict) -> None:
        ap = f1["authority_passive"][0]
        aa = f1["authority_assertive"][0]
        sp = fmt_ci(f1["authority_span"])
        yr = f"{100 * f1['yield_rate']:.1f}" if not np.isnan(f1["yield_rate"]) else "n/a"
        lat = (
            f"{f1['median_yield_latency_steps']:.0f}"
            if f1.get("median_yield_latency_steps") is not None
            else "-"
        )
        sw2 = (
            f"{100 * f1['switch_yield_rate_phase2']:.1f}"
            if not np.isnan(f1["switch_yield_rate_phase2"])
            else "n/a"
        )
        if "role_hat_passive" in f1 and "role_hat_assertive" in f1:
            rh = f"{f1['role_hat_passive'][0]:.2f} -> {f1['role_hat_assertive'][0]:.2f}"
        else:
            rh = "-"
        lines.append(
            f"| {label} | {n_s} | {ap:.2f} | {aa:.2f} | {sp} | {yr} | {lat} | {sw2} | {rh} |"
        )

    for bkey in ("rigid:heading", "compliant:bar", "scripted:firm", "scripted:mild"):
        if bkey in baselines:
            add_f1_row(f"`{bkey}`", "1", baselines[bkey]["form1_probes"])

    for arm in ("fixed_side", "mirror_fixed", "varied_pool"):
        if arm in act_families:
            items = act_families[arm]
            ap = float(np.mean([x["form1_probes"]["authority_passive"][0] for x in items]))
            aa = float(np.mean([x["form1_probes"]["authority_assertive"][0] for x in items]))
            sp = float(np.mean([x["form1_probes"]["authority_span"][0] for x in items]))
            yr = float(np.mean([x["form1_probes"]["yield_rate"] for x in items]))
            sw2 = float(np.mean([x["form1_probes"]["switch_yield_rate_phase2"] for x in items]))
            lines.append(
                f"| Mario ACT `{arm}` | {len(items)} | {ap:.2f} | {aa:.2f} | "
                f"{sp:+.2f} (3-seed mean) | {100 * yr:.1f} | - | {100 * sw2:.1f} | - |"
            )

    for fam in ("B640x4", "S2G", "S2IB", "S2GB", "P3S"):
        if fam in ryan_family_agg:
            agg = ryan_family_agg[fam]
            add_f1_row(f"**Ryan `{fam}`**", str(agg["n_seeds"]), agg["form1_probes"])

    if contrasts:
        lines += [
            "",
            "### Paired Form 1 Contrasts vs Ryan Stage 1 (`B640x4`, fixed-passive baseline, "
            "paired over seeds 0..19)",
            "",
            "| Contrast | Delta Authority Span [95% CI] | Delta Auth Assertive [95% CI] | "
            "Delta Yield Rate (pp) [95% CI] | Delta Switch Ph2 Yield (pp) [95% CI] |",
            "|---|---:|---:|---:|---:|",
        ]
        for cname, c in contrasts.items():
            yr_ci = [100 * x for x in c["yield_rate"]]
            sw_ci = [100 * x for x in c["switch_yield_phase2"]]
            lines.append(
                f"| `{cname}` | {fmt_ci(c['authority_span'])} | {fmt_ci(c['authority_assertive'])} "
                f"| {yr_ci[0]:+.1f} [{yr_ci[1]:+.1f}, {yr_ci[2]:+.1f}] "
                f"| {sw_ci[0]:+.1f} [{sw_ci[1]:+.1f}, {sw_ci[2]:+.1f}] |"
            )

    lines += [
        "",
        "## 2. Form 2: T1 Cross-Play & Symmetry "
        "(24 paired seeds/ckpt, Lucas scripted partners + self/mirror)",
        "",
        "| Policy / Family | self | mirror_self | easy | firm | mild | changer | wrong | "
        "self side_bias |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for arm in ("fixed_side", "mirror_fixed", "varied_pool"):
        if arm in act_families:
            items = act_families[arm]
            vals = [
                f"{100 * np.mean([x['form2_symmetry'][k]['success_rate'][0] for x in items]):.1f}%"
                for k in ("self", "mirror_self", "easy", "firm", "mild", "changer", "wrong")
            ]
            sb = float(np.mean([x["form2_symmetry"]["self"]["side_bias"] for x in items]))
            lines.append(f"| Mario ACT `{arm}` | " + " | ".join(vals) + f" | {sb:.2f} |")
    for fam in ("B640x4", "S2G", "S2IB", "S2GB", "P3S"):
        if fam in ryan_family_agg:
            f2 = ryan_family_agg[fam]["form2_symmetry"]
            vals = [
                f"{100 * f2[k]['success_rate'][0]:.1f}%"
                for k in ("self", "mirror_self", "easy", "firm", "mild", "changer", "wrong")
            ]
            sb = f2["self"]["side_bias"]
            sb_s = f"{sb:.2f}" if sb is not None and not np.isnan(sb) else "n/a"
            lines.append(f"| **Ryan `{fam}`** | " + " | ".join(vals) + f" | {sb_s} |")

    if stranger_agg:
        lines += [
            "",
            "## 3. True Zero-Shot Neural Stranger Matrix on T1 "
            "(both seat orders, 24 paired seeds = 48 eps/pair)",
            "",
            "None of Ryan's checkpoints ever trained with another neural network "
            "(only scripted partners), so every row below is a never-met stranger pairing.",
            "",
            "| Pairing Group | Pairs | Episodes | Success [95% CI] | Side bias | Main outcomes |",
            "|---|---:|---:|---:|---:|---|",
        ]
        for grp, info in stranger_agg.items():
            s = info["summary"]
            oc_str = ", ".join(
                f"{k}:{v}" for k, v in sorted(info["outcomes"].items(), key=lambda kv: -kv[1])
            )
            sb = s["side_bias"]
            sb_s = f"{sb:.2f}" if sb is not None and not np.isnan(sb) else "n/a"
            lines.append(
                f"| {grp} | {info['n_pairs']} | {s['n']} | "
                f"{fmt_ci(s['success_rate'], pct=True)} | {sb_s} | {oc_str} |"
            )

    lines += [
        "",
        "## 4. Diagnostic Note: Why Ryan Stage 2/3 Score 0% on Lucas `Scripted('easy')`",
        "",
        "Despite scoring 79.2% (`self`), 72.9% (never-met `P3S x P3S`), 60.4% (`firm`/`changer`), "
        "and 77.1% against Ryan's own `ComplianceAgent`, every Stage 2/3 policy scores 0% against "
        "Lucas's `Scripted('easy')` (`P3S_s72`: 14 timeouts, 10 collisions, 0 detaches). "
        "Step-level inspection (`seeds 2000-2002`) shows `P3S_s72` carries the bar to within "
        "`0.28-0.73 m` of the goal, where `Scripted('easy')`'s active force-amplification law "
        "(`follow = bar_v + felt / 8.0 * max_speed`) generates `3.4-4.7 N` residual pushes that "
        "trigger false-positive leadership detection (`role_hat` reaches `0.80-0.94`), causing "
        "`P3S` to yield and drift away from the goal. Rigid `B640x4` (`role_hat = 0.00`) ignores "
        "the push and completes 27.1%.",
        "",
        "## 5. Per-Checkpoint Breakdown (Ryan `rolecarry`)",
        "",
        "| Checkpoint | Family | Auth pass | Auth assrt | Span | Yield (%) | Switch ph2 (%) | "
        "Role head (p->a) | self | mirror | easy | firm | changer |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for fam, ckpts in RYAN_FAMILIES.items():
        for ck in ckpts:
            if ck not in ryan_results:
                continue
            r = ryan_results[ck]
            f1 = r["form1_probes"]
            f2 = r["form2_symmetry"]
            rh = (
                f"{f1['role_hat_passive'][0]:.2f}->{f1['role_hat_assertive'][0]:.2f}"
                if "role_hat_passive" in f1
                else "-"
            )
            lines.append(
                f"| `{ck}` | `{fam}` | {f1['authority_passive'][0]:.2f} | "
                f"{f1['authority_assertive'][0]:.2f} | {f1['authority_span'][0]:+.2f} | "
                f"{100 * f1['yield_rate']:.0f} | {100 * f1['switch_yield_rate_phase2']:.0f} | "
                f"{rh} | {100 * f2['self']['success_rate'][0]:.0f}% | "
                f"{100 * f2['mirror_self']['success_rate'][0]:.0f}% | "
                f"{100 * f2['easy']['success_rate'][0]:.0f}% | "
                f"{100 * f2['firm']['success_rate'][0]:.0f}% | "
                f"{100 * f2['changer']['success_rate'][0]:.0f}% |"
            )

    report_path = RESULTS_ROOT / "unified_team_probes_report.md"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {report_path}", flush=True)

    # Plot 3-panel summary figure
    _plot_unified_figure(baselines, act_families, ryan_family_agg, stranger_agg)


def _plot_unified_figure(
    baselines: dict,
    act_families: dict,
    ryan_family_agg: dict,
    stranger_agg: dict,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(17.5, 5.2), dpi=180)
    plt.rcParams.update({"font.size": 9.5})

    # Panel A: Form 1 Authority Span & Yield Rate
    ax = axes[0]
    labels, spans, span_lo, span_hi, yields, colors = [], [], [], [], [], []
    entries = []
    if "rigid:heading" in baselines:
        entries.append(("Rigid", baselines["rigid:heading"]["form1_probes"], "#7f7f7f"))
    if "compliant:bar" in baselines:
        entries.append(("Comply", baselines["compliant:bar"]["form1_probes"], "#9ecae1"))
    if "fixed_side" in act_families:
        items = act_families["fixed_side"]
        entries.append(
            (
                "ACT\nfixed",
                {
                    "authority_span": [
                        float(np.mean([x["form1_probes"]["authority_span"][0] for x in items])),
                        float(np.mean([x["form1_probes"]["authority_span"][1] for x in items])),
                        float(np.mean([x["form1_probes"]["authority_span"][2] for x in items])),
                    ],
                    "yield_rate": float(np.mean([x["form1_probes"]["yield_rate"] for x in items])),
                },
                "#fdae6b",
            )
        )
    if "varied_pool" in act_families:
        items = act_families["varied_pool"]
        entries.append(
            (
                "ACT\nvaried",
                {
                    "authority_span": [
                        float(np.mean([x["form1_probes"]["authority_span"][0] for x in items])),
                        float(np.mean([x["form1_probes"]["authority_span"][1] for x in items])),
                        float(np.mean([x["form1_probes"]["authority_span"][2] for x in items])),
                    ],
                    "yield_rate": float(np.mean([x["form1_probes"]["yield_rate"] for x in items])),
                },
                "#e6550d",
            )
        )
    ryan_colors = {
        "B640x4": "#d62728",
        "S2G": "#9467bd",
        "S2IB": "#1f77b4",
        "S2GB": "#17becf",
        "P3S": "#2ca02c",
    }
    for fam in ("B640x4", "S2G", "S2IB", "S2GB", "P3S"):
        if fam in ryan_family_agg:
            entries.append(
                (f"RL\n{fam}", ryan_family_agg[fam]["form1_probes"], ryan_colors[fam])
            )

    for lbl, f1, col in entries:
        labels.append(lbl)
        s = f1["authority_span"]
        spans.append(s[0])
        span_lo.append(max(0.0, s[0] - s[1]))
        span_hi.append(max(0.0, s[2] - s[0]))
        yields.append(f1["yield_rate"])
        colors.append(col)

    x = np.arange(len(labels))
    w = 0.38
    ax.bar(
        x - w / 2,
        spans,
        width=w,
        color=colors,
        alpha=0.88,
        yerr=[span_lo, span_hi],
        capsize=3,
        label="Authority span",
    )
    ax.bar(
        x + w / 2,
        yields,
        width=w,
        color=colors,
        alpha=0.38,
        hatch="//",
        edgecolor="#222222",
        linewidth=0.7,
        label="Yield rate",
    )
    ax.axhline(0, color="#333333", linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylim(-0.05, 1.08)
    ax.set_ylabel("Score (0 to 1)")
    ax.set_title("A. Form 1: ProbeTidyCarry (1 N planar probe)")
    ax.legend(frameon=False, loc="upper left", fontsize=8)
    ax.grid(axis="y", alpha=0.25)

    # Panel B: Form 2 T1 Cross-Play vs Lucas Scripted Partners + Self/Mirror
    ax = axes[1]
    partners = ["self", "mirror_self", "easy", "firm", "mild", "changer"]
    plot_arms = [
        ("Ryan B640x4 (Stg 1)", "ryan", "B640x4", "#d62728"),
        ("Ryan S2IB (Stg 2)", "ryan", "S2IB", "#1f77b4"),
        ("Ryan P3S (Ph 3)", "ryan", "P3S", "#2ca02c"),
        ("Mario ACT varied", "act", "varied_pool", "#e6550d"),
    ]
    xp = np.arange(len(partners))
    bw = 0.19
    for idx, (lbl, src, key, col) in enumerate(plot_arms):
        ys = []
        for p in partners:
            if src == "ryan" and key in ryan_family_agg:
                ys.append(100 * ryan_family_agg[key]["form2_symmetry"][p]["success_rate"][0])
            elif src == "act" and key in act_families:
                rates = [it["form2_symmetry"][p]["success_rate"][0] for it in act_families[key]]
                ys.append(100 * float(np.mean(rates)))
            else:
                ys.append(0.0)
        ax.bar(xp + (idx - 1.5) * bw, ys, width=bw, color=col, alpha=0.88, label=lbl)
    ax.set_xticks(xp)
    ax.set_xticklabels(["self", "mirror", "easy", "firm", "mild", "changer"], fontsize=8.5)
    ax.set_ylim(0, 105)
    ax.set_ylabel("T1 Success Rate (%)")
    ax.set_title("B. Form 2: T1 Cross-Play (Lucas Scripted + Self/Mirror)")
    ax.legend(frameon=False, loc="upper right", fontsize=7.8)
    ax.grid(axis="y", alpha=0.25)

    # Panel C: Zero-Shot Neural Stranger Matrix
    ax = axes[2]
    if stranger_agg:
        g_labels = list(stranger_agg.keys())
        g_means, g_lo, g_hi = [], [], []
        for g in g_labels:
            m, lo, hi = stranger_agg[g]["summary"]["success_rate"]
            g_means.append(100 * m)
            g_lo.append(max(0.0, 100 * (m - lo)))
            g_hi.append(max(0.0, 100 * (hi - m)))
        g_cols = [
            "#2ca02c"
            if g.startswith("P3S x P3S") or g.startswith("P3S x S2")
            else "#1f77b4"
            if g.startswith("S2")
            else "#d62728"
            if "B640x4" in g
            else "#e6550d"
            for g in g_labels
        ]
        yg = np.arange(len(g_labels))
        ax.barh(yg, g_means, xerr=[g_lo, g_hi], color=g_cols, alpha=0.88, capsize=3)
        ax.set_yticks(yg)
        ax.set_yticklabels(g_labels, fontsize=7.8)
        ax.invert_yaxis()
        ax.set_xlim(0, 105)
        ax.set_xlabel("T1 Zero-Shot Stranger Success (%)")
        ax.set_title("C. Never-Met Neural Strangers (both seat orders)")
        ax.grid(axis="x", alpha=0.25)

    fig.tight_layout()
    FIGURES_ROOT.mkdir(parents=True, exist_ok=True)
    fig_path = FIGURES_ROOT / "fig_unified_team_probes.png"
    fig.savefig(fig_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {fig_path}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-probe", type=int, default=20)
    ap.add_argument("--n-sym", type=int, default=24)
    ap.add_argument("--n-stranger", type=int, default=24)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--skip-existing", action="store_true")
    args = ap.parse_args()

    RYAN_OUT_DIR.mkdir(parents=True, exist_ok=True)
    t_all = time.time()

    # Stage 1: Evaluate compliant:bar + all 14 Ryan checkpoints in parallel
    ckpt_tasks = []
    compliant_path = RYAN_OUT_DIR / "eval_compliant_bar.json"
    if not (args.skip_existing and compliant_path.exists()):
        ckpt_tasks.append(("baseline", "compliant_bar", "compliant:bar", args.n_probe, args.n_sym))

    for fam, ckpts in RYAN_FAMILIES.items():
        for ck in ckpts:
            out_p = RYAN_OUT_DIR / f"eval_{ck}.json"
            if args.skip_existing and out_p.exists():
                continue
            ckpt_path = RYAN_CKPT_ROOT / ck / "final.pt"
            if not ckpt_path.exists():
                raise FileNotFoundError(f"Missing extracted checkpoint: {ckpt_path}")
            ckpt_tasks.append((fam, ck, f"rolecarry:{ckpt_path}", args.n_probe, args.n_sym))

    print(
        f"[Option B] Launching {len(ckpt_tasks)} checkpoint evaluations "
        f"across {args.workers} workers...",
        flush=True,
    )
    if ckpt_tasks:
        with ProcessPoolExecutor(max_workers=args.workers, initializer=_worker_init) as ex:
            futs = {ex.submit(_eval_one_checkpoint, t): t for t in ckpt_tasks}
            for fut in as_completed(futs):
                res = fut.result()
                out_p = RYAN_OUT_DIR / f"eval_{res['name']}.json"
                out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
                f1 = res["form1_probes"]
                sp = f1["authority_span"]
                f2_brief = ""
                if res["form2_symmetry"]:
                    f2 = res["form2_symmetry"]
                    f2_brief = (
                        f" | self={100 * f2['self']['success_rate'][0]:.0f}%"
                        f" easy={100 * f2['easy']['success_rate'][0]:.0f}%"
                        f" firm={100 * f2['firm']['success_rate'][0]:.0f}%"
                        f" chg={100 * f2['changer']['success_rate'][0]:.0f}%"
                    )
                print(
                    f"  done {res['name']:12s} ({res['elapsed_s']:5.1f}s) "
                    f"span={sp[0]:+.2f} yield={100 * f1['yield_rate']:4.0f}% "
                    f"sw2={100 * f1['switch_yield_rate_phase2']:4.0f}%{f2_brief}",
                    flush=True,
                )

    # Load all checkpoint results
    compliant_res = (
        json.loads(compliant_path.read_text(encoding="utf-8")) if compliant_path.exists() else None
    )
    ryan_results: dict[str, dict] = {}
    for ckpts in RYAN_FAMILIES.values():
        for ck in ckpts:
            p = RYAN_OUT_DIR / f"eval_{ck}.json"
            if p.exists():
                ryan_results[ck] = json.loads(p.read_text(encoding="utf-8"))

    # Stage 2: Zero-shot neural stranger matrix
    stranger_path = RYAN_OUT_DIR / "strangers_matrix.json"
    if args.skip_existing and stranger_path.exists():
        stranger_results = json.loads(stranger_path.read_text(encoding="utf-8"))
    else:
        pair_tasks = [
            (grp, a, b, args.n_stranger)
            for grp, pairs in STRANGER_GROUPS.items()
            for a, b in pairs
        ]
        print(
            f"[Option B] Launching {len(pair_tasks)} zero-shot stranger pairs "
            f"across {args.workers} workers...",
            flush=True,
        )
        stranger_results = []
        with ProcessPoolExecutor(max_workers=args.workers, initializer=_worker_init) as ex:
            futs = {ex.submit(_eval_one_stranger_pair, t): t for t in pair_tasks}
            for fut in as_completed(futs):
                res = fut.result()
                stranger_results.append(res)
                s = res["summary"]["success_rate"]
                print(
                    f"  done pair {res['pair']:44s} ({res['elapsed_s']:5.1f}s) "
                    f"succ={100 * s[0]:4.1f}% [{100 * s[1]:.0f},{100 * s[2]:.0f}]",
                    flush=True,
                )
        group_order = list(STRANGER_GROUPS.keys())
        stranger_results.sort(key=lambda r: (group_order.index(r["group"]), r["pair"]))
        stranger_path.write_text(json.dumps(stranger_results, indent=2), encoding="utf-8")

    # Stage 3: Unified summary, Markdown report & comparison figure
    _build_report_and_figure(ryan_results, compliant_res, stranger_results)
    print(f"[Option B] Complete in {time.time() - t_all:.1f}s", flush=True)


if __name__ == "__main__":
    main()
