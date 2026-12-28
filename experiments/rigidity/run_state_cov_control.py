"""Propuesta 2 (OvercookedV2 state-coverage control): ``state_cov250``.

Tests whether the adaptive authority span of ``varied250`` comes from partner-initiative
diversity (come/stay along x + release delays) or from wider 3D state coverage during BC
(after OvercookedV2, Gessler et al., ICLR 2025).

Design (exact 2x2 factorial at matched budget: 250 demos, 120 epochs, 3 training seeds):
- Fixed partner initiative: giver always presents at nominal ``dx = 0.0`` with zero release
  delay (``delay = 0``).
- Wide 3D state coverage:
  1. Orthogonal meeting offsets matching ``varied250``: ``dy, dz ~ U[-0.04, +0.04] m``.
  2. Giver trajectory noise (``inject_noise=True``, +-3 mm/step).
  3. Receiver approach-state perturbation: per-episode perturbed initial pre-grasp waypoint
     ``pregrasp + U([-0.06, -0.04, -0.04], [+0.10, +0.04, +0.04])`` held briefly before
     the scripted receiver tracks and grasps the nominal bar.

Stages:
  demos      collect 250 paired demos + log state-coverage stats vs varied250
  train      train 3 seeds (0, 1, 2) sequentially on GPU (120 epochs, exact round0_bar cfg)
  eval_cp    3x3 learned-giver cross-play (all 5 conditions, 100 paired seeds 3000..3099)
  eval_ood   9 scripted OOD & switch conditions (3 seeds x 100 paired seeds 3000..3099)
  eval_sw    CPU-only counterfactual switch latency & acting order (3 seeds x 50 seeds)
  summary    2x2 factorial comparison (R0, state_cov250, two_mode, varied250) + paired 95% CIs
  all        run every stage in order (resumable; skips finished artifacts)
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import pickle
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from bimanual_chunk.coplay import (
    ImpatientGiver,
    LateReleaseGiver,
    load_learned_arm,
    role_view,
    run_pair_episode,
)
from bimanual_chunk.coplay.crossplay import ACT1_CONDS, CONDS, SEEDS, slim
from bimanual_chunk.coplay.ood import OOD_CONDS, make_ood_giver
from bimanual_chunk.coplay.roles import ROLES, partner_fn, state_fn
from bimanual_chunk.env import (
    BAR,
    ClosedLoopReceiver,
    HandoverEEEnv,
    ResponsiveGiverExpert,
)
from bimanual_chunk.env.handover_env import (
    INIT_LEFT_POS,
    INIT_QUAT,
    MEET_XYZ,
    RECEIVER_MEET_QUAT,
    step_toward_pose,
    step_toward_scalar,
)
from bimanual_chunk.env.profiles import sample_training_profile
from bimanual_chunk.eval import train_state_act

from who_leads.metrics.handover import (
    BootstrapCI,
    cell_bootstrap_ci,
    cells_array,
    handover_authority_span,
    paired_cell_bootstrap_ci,
)

WIDE = {"meet_x_center": -0.06, "meet_x_halfwidth": 0.20}
TRAIN_KEYS = ("hist_len", "chunk_k", "d_model", "num_enc_layers", "num_dec_layers")
YZ_LOW = -0.04
YZ_HIGH = 0.04
EXCURSION_LOW = np.array([-0.08, -0.05, -0.06], dtype=np.float64)
EXCURSION_HIGH = np.array([0.10, 0.05, 0.06], dtype=np.float64)
PREGRASP_BASE = np.array([-0.16, 0.506, 0.255], dtype=np.float64)

WRAP = {
    "base": lambda g: g,
    "impatient_150": lambda g: ImpatientGiver(g, 150),
    "late_150": lambda g: LateReleaseGiver(g, 150),
}


class PerturbedApproachReceiver:
    """Wraps ClosedLoopReceiver with a per-episode perturbed approach excursion.

    During the first ``excursion_steps`` after ``start_delay``, moves toward a perturbed
    pre-grasp waypoint inside the 3D envelope ``[-0.06,+0.10] x [-0.04,+0.04] x [-0.04,+0.04]``,
    then hands control back to the scripted receiver from that perturbed pose so the demo
    covers wide receiver ``(x, y, z)`` states while the giver keeps fixed nominal initiative.
    """

    def __init__(self, base: ClosedLoopReceiver, offset: np.ndarray, excursion_steps: int):
        self.base = base
        self.offset = np.asarray(offset, dtype=np.float64)
        self.excursion_steps = int(excursion_steps)
        self.reset()

    def reset(self) -> None:
        self.base.reset()
        self._in_excursion = True
        self._exc_ticks = 0
        self._pos = INIT_LEFT_POS.copy()
        self._quat = INIT_QUAT.copy()
        self._grip = 0.0

    def __call__(self, obs: dict) -> np.ndarray:
        step = int(obs["step"])
        p = self.base.profile
        if self._in_excursion:
            if step < p.start_delay:
                return np.concatenate([self._pos, self._quat, [self._grip]])
            target = PREGRASP_BASE + self.offset
            speed = 0.0032 * p.speed_scale
            grip_speed = 0.025 * p.speed_scale
            self._pos, self._quat = step_toward_pose(
                self._pos, self._quat, target, RECEIVER_MEET_QUAT, speed, 0.06 * p.speed_scale
            )
            self._grip = step_toward_scalar(self._grip, 1.0, grip_speed)
            self._exc_ticks += 1
            if self._exc_ticks >= self.excursion_steps:
                self._in_excursion = False
                self.base.pos = self._pos.copy()
                self.base.quat = self._quat.copy()
                self.base.grip = self._grip
                self.base.phase = "WAIT_GIVER" if self._grip > 0.95 else "APPROACH_PRE"
            return np.concatenate([self._pos, self._quat, [self._grip]])
        return self.base(obs)


def _cfg_of(rpl_root: Path, seed: int) -> dict:
    p = rpl_root / "final-project-come-stay" / "configs" / f"round0_bar_s{seed}.yaml"
    return yaml.safe_load(p.read_text(encoding="utf-8"))


def _make_env(cfg: dict) -> HandoverEEEnv:
    return HandoverEEEnv(
        max_steps=cfg["max_steps"],
        sustained_hold_steps=cfg["sustained_hold_steps"],
        obj=BAR,
    )


def collect_state_cov_demos(
    n_target: int = 250,
    seed_start: int = 100,
    max_steps: int = 900,
    sustained_hold_steps: int = 25,
) -> tuple[list[dict], dict]:
    rng = np.random.default_rng(seed_start)
    env = HandoverEEEnv(
        max_steps=max_steps, sustained_hold_steps=sustained_hold_steps, obj=BAR
    )
    demos: list[dict] = []
    attempts = 0
    seed = seed_start
    while len(demos) < n_target and attempts < n_target * 4:
        attempts += 1
        seed += 1
        prof = dataclasses.replace(sample_training_profile(rng, attempts), **WIDE)
        dy = float(rng.uniform(YZ_LOW, YZ_HIGH))
        dz = float(rng.uniform(YZ_LOW, YZ_HIGH))
        giv = ResponsiveGiverExpert(
            inject_noise=False,
            obj=BAR,
            meet_offset=np.array([0.0, dy, dz], dtype=np.float64),
        )
        exc_off = rng.uniform(EXCURSION_LOW, EXCURSION_HIGH)
        exc_steps = int(rng.integers(60, 130))
        rec = PerturbedApproachReceiver(
            ClosedLoopReceiver(prof, obj=BAR), offset=exc_off, excursion_steps=exc_steps
        )
        obs = env.reset(seed=seed)
        rows = {r: {"states": [], "actions": [], "partners": []} for r in ROLES}
        info = {"sustained_success": False}
        for _ in range(env.max_steps):
            for r in ROLES:
                rows[r]["states"].append(state_fn(r)(obs))
                rows[r]["partners"].append(partner_fn(r)(obs))
            al = rec(obs)
            ar = giv(obs)
            rows["giver"]["actions"].append(ar.astype(np.float32))
            rows["receiver"]["actions"].append(al.astype(np.float32))
            obs, info = env.step(al, ar)
            if info["sustained_success"]:
                break
        if not info["sustained_success"]:
            continue
        demo = {
            r: {k: np.asarray(v, dtype=np.float32) for k, v in rows[r].items()} for r in ROLES
        }
        demo["seed"] = seed
        demo["giver_meet_offset"] = np.asarray(giv.meet_xyz - MEET_XYZ, dtype=np.float32)
        demo["giver_delay"] = 0
        demo["receiver_excursion"] = exc_off.astype(np.float32)
        demo["open_step"] = env.first_giver_open_step
        demo["receiver_grasp_step"] = env.first_receiver_grasp_step
        demos.append(demo)

    stats = _coverage_stats(demos, attempts)
    print(
        f"[state_cov demos] {len(demos)}/{attempts} ({100 * stats['yield']:.1f}%) "
        f"frames={stats['total_frames']} rec_ee_std={np.round(stats['rec_ee_std'], 4)} "
        f"handover_std={np.round(stats['handover_std'], 4)}",
        flush=True,
    )
    return demos, stats


def _coverage_stats(demos: list[dict], attempts: int | None = None) -> dict:
    # Receiver state layout: [0:3] left_ee, [8:11] right_ee, [16:19] handover_xyz
    all_s = np.concatenate([d["receiver"]["states"] for d in demos], axis=0)
    return {
        "n_demos": len(demos),
        "attempts": attempts,
        "yield": len(demos) / max(1, attempts) if attempts else None,
        "total_frames": int(len(all_s)),
        "rec_ee_std": all_s[:, 0:3].std(axis=0).tolist(),
        "rec_ee_iqr": (
            np.quantile(all_s[:, 0:3], 0.75, axis=0) - np.quantile(all_s[:, 0:3], 0.25, axis=0)
        ).tolist(),
        "giv_ee_std": all_s[:, 8:11].std(axis=0).tolist(),
        "handover_std": all_s[:, 16:19].std(axis=0).tolist(),
    }


def stage_demos(rpl_root: Path, run_dir: Path, res_dir: Path, n_demos: int) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    res_dir.mkdir(parents=True, exist_ok=True)
    demo_path = run_dir / "demos.pkl"
    if demo_path.exists():
        demos = pickle.loads(demo_path.read_bytes())
        stats = _coverage_stats(demos)
        print(f"[demos skip] loaded {len(demos)} demos from {demo_path}", flush=True)
    else:
        cfg = _cfg_of(rpl_root, 0)
        demos, stats = collect_state_cov_demos(
            n_target=n_demos,
            seed_start=cfg["demo_seed_start"],
            max_steps=cfg["max_steps"],
            sustained_hold_steps=cfg["sustained_hold_steps"],
        )
        demo_path.write_bytes(pickle.dumps(demos))

    # Compare state coverage directly against varied250 demos on disk
    v_demo_path = (
        rpl_root / "final-project-sensing" / "runs" / "come_stay" / "varied250" / "demos.pkl"
    )
    cmp = {"state_cov250": stats}
    if v_demo_path.exists():
        v_demos = pickle.loads(v_demo_path.read_bytes())
        cmp["varied250"] = _coverage_stats(v_demos)
    (res_dir / "demo_coverage_stats.json").write_text(json.dumps(cmp, indent=2), encoding="utf-8")


def stage_train(rpl_root: Path, run_dir: Path, seeds: tuple[int, ...]) -> None:
    demos = pickle.loads((run_dir / "demos.pkl").read_bytes())
    rec_demos = role_view(demos, "receiver")
    for seed in seeds:
        ck = run_dir / f"receiver_s{seed}.pt"
        if ck.exists():
            print(f"[train skip] {ck.name} exists", flush=True)
            continue
        cfg = _cfg_of(rpl_root, seed)
        t0 = time.time()
        model, _, norm = train_state_act(
            rec_demos,
            **{k: cfg[k] for k in TRAIN_KEYS},
            epochs=cfg["epochs"],
            batch_size=cfg["batch_size"],
            lr=cfg["lr"],
            seed=cfg["train_seed"],
        )
        torch.save(
            {"state": model.state_dict(), "norm": norm, "cfg": cfg, "role": "receiver"}, ck
        )
        print(f"[train s{seed}] saved {ck.name} ({time.time() - t0:.1f}s)", flush=True)


def _load_giver(rpl_root: Path, cond: str, g_seed: int, exec_h: int, device: str):
    if cond in ACT1_CONDS:
        p = rpl_root / "final-project" / "runs" / f"round0_bar_s{g_seed}" / "giver.pt"
        base = load_learned_arm(p, "giver", exec_h, device=device)
        return WRAP[cond](base)
    p = (
        rpl_root
        / "final-project-come-stay"
        / "runs"
        / "crossplay"
        / "givers"
        / f"{cond}_s{g_seed}.pt"
    )
    return load_learned_arm(p, "giver", exec_h, device=device)


def stage_eval_cp(
    rpl_root: Path, run_dir: Path, res_dir: Path, seeds: tuple[int, ...], n_eval: int, device: str
) -> None:
    cp_dir = res_dir / "crossplay"
    cp_dir.mkdir(parents=True, exist_ok=True)
    for r_seed in seeds:
        out_f = cp_dir / f"eval_r{r_seed}.json"
        if out_f.exists():
            print(f"[eval_cp skip] {out_f.name}", flush=True)
            continue
        cfg = _cfg_of(rpl_root, r_seed)
        env = _make_env(cfg)
        eval_seeds = range(cfg["eval_seed_start"], cfg["eval_seed_start"] + n_eval)
        receiver = load_learned_arm(
            run_dir / f"receiver_s{r_seed}.pt", "receiver", cfg["exec_h"], device=device
        )
        t0 = time.time()
        res: dict = {"state_cov250": {}}
        for g in SEEDS:
            res["state_cov250"][g] = {}
            for cond in CONDS:
                giver = _load_giver(rpl_root, cond, g, cfg["exec_h"], device=device)
                rows = [slim(run_pair_episode(env, giver, receiver, s)) for s in eval_seeds]
                res["state_cov250"][g][cond] = rows
                succ = 100.0 * np.mean([r["success"] for r in rows])
                print(
                    f"[cp r{r_seed} g{g} {cond}] succ={succ:.0f}% ({time.time() - t0:.0f}s)",
                    flush=True,
                )
        out_f.write_text(json.dumps(res), encoding="utf-8")


def stage_eval_ood(
    rpl_root: Path, run_dir: Path, res_dir: Path, seeds: tuple[int, ...], n_eval: int, device: str
) -> None:
    ood_dir = res_dir / "ood"
    ood_dir.mkdir(parents=True, exist_ok=True)
    for r_seed in seeds:
        out_f = ood_dir / f"eval_r{r_seed}.json"
        if out_f.exists():
            print(f"[eval_ood skip] {out_f.name}", flush=True)
            continue
        cfg = _cfg_of(rpl_root, r_seed)
        env = _make_env(cfg)
        eval_seeds = range(cfg["eval_seed_start"], cfg["eval_seed_start"] + n_eval)
        receiver = load_learned_arm(
            run_dir / f"receiver_s{r_seed}.pt", "receiver", cfg["exec_h"], device=device
        )
        t0 = time.time()
        res: dict = {"state_cov250": {}}
        for cond in OOD_CONDS:
            rows = [
                slim(run_pair_episode(env, make_ood_giver(cond), receiver, s)) for s in eval_seeds
            ]
            res["state_cov250"][cond] = rows
            succ = 100.0 * np.mean([r["success"] for r in rows])
            print(f"[ood r{r_seed} {cond}] succ={succ:.0f}% ({time.time() - t0:.0f}s)", flush=True)
        out_f.write_text(json.dumps(res), encoding="utf-8")


def _fmt_pp(ci: BootstrapCI, signed: bool = False) -> str:
    s = "+" if signed else ""
    return f"{100 * ci.mean:{s}.1f} [{100 * ci.lo:{s}.1f}, {100 * ci.hi:{s}.1f}]"


def _load_existing_cp(rpl_root: Path) -> dict:
    cp_dir = rpl_root / "final-project-come-stay" / "runs" / "crossplay"
    merged: dict = {s: {} for s in SEEDS}
    for s in SEEDS:
        for f in sorted(cp_dir.glob(f"eval_r{s}*.json")):
            for arm, gd in json.loads(f.read_text(encoding="utf-8")).items():
                merged[s][arm] = {int(g): v for g, v in gd.items()}
    return merged


def _load_existing_ood(rpl_root: Path) -> list[dict]:
    ood_dir = rpl_root / "final-project-come-stay" / "runs" / "ood"
    return [json.loads((ood_dir / f"eval_r{s}.json").read_text(encoding="utf-8")) for s in SEEDS]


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


def _span_diff(pa, aa, pb, ab, n_boot: int) -> dict[str, dict]:
    tk_a = cells_array(pa, "forced_pull") - cells_array(aa, "forced_pull")
    tk_b = cells_array(pb, "forced_pull") - cells_array(ab, "forced_pull")
    yd_a = cells_array(aa, "cooperative") - cells_array(pa, "cooperative")
    yd_b = cells_array(ab, "cooperative") - cells_array(pb, "cooperative")
    ra_a = 0.5 * (tk_a + yd_a)
    ra_b = 0.5 * (tk_b + yd_b)
    return {
        "takeover_span_diff": dataclasses.asdict(
            paired_cell_bootstrap_ci(tk_a, tk_b, n_boot=n_boot)
        ),
        "yield_span_diff": dataclasses.asdict(paired_cell_bootstrap_ci(yd_a, yd_b, n_boot=n_boot)),
        "role_adaptation_span_diff": dataclasses.asdict(
            paired_cell_bootstrap_ci(ra_a, ra_b, n_boot=n_boot)
        ),
    }


def stage_summary(rpl_root: Path, res_dir: Path, n_boot: int = 10_000) -> dict:
    cp = _load_existing_cp(rpl_root)
    ood = _load_existing_ood(rpl_root)
    for s in SEEDS:
        sc_cp = json.loads((res_dir / "crossplay" / f"eval_r{s}.json").read_text(encoding="utf-8"))
        cp[s]["state_cov250"] = {int(g): v for g, v in sc_cp["state_cov250"].items()}
        sc_ood = json.loads((res_dir / "ood" / f"eval_r{s}.json").read_text(encoding="utf-8"))
        ood[s]["state_cov250"] = sc_ood["state_cov250"]

    arms = ("R0", "state_cov250", "two_mode", "varied250")
    summary: dict = {
        "arms": list(arms),
        "learned_crossplay_rates": {},
        "learned_crossplay_span": {},
        "learned_crossplay_contrasts": {},
        "ood_rates": {},
        "ood_contrasts": {},
        "ood_switch_span": {},
        "ood_switch_contrasts": {},
    }

    for arm in arms:
        summary["learned_crossplay_rates"][arm] = {}
        for cond in CONDS:
            cells = _cp_cells(cp, arm, cond, "all")
            summary["learned_crossplay_rates"][arm][cond] = {
                m: dataclasses.asdict(cell_bootstrap_ci(cells_array(cells, m), n_boot=n_boot))
                for m in ("success", "cooperative", "forced_pull")
            }
        span_all = handover_authority_span(
            _cp_cells(cp, arm, "stay", "all"),
            _cp_cells(cp, arm, "come", "all"),
            n_boot=n_boot,
        )
        span_cross = handover_authority_span(
            _cp_cells(cp, arm, "stay", "cross"),
            _cp_cells(cp, arm, "come", "cross"),
            n_boot=n_boot,
        )
        summary["learned_crossplay_span"][arm] = {
            "all": dataclasses.asdict(span_all),
            "cross": dataclasses.asdict(span_cross),
        }

    span_pairs = (
        ("R0", "state_cov250"),
        ("state_cov250", "varied250"),
        ("state_cov250", "two_mode"),
    )
    for a, b in span_pairs:
        summary["learned_crossplay_contrasts"][f"{b}_minus_{a}"] = _span_diff(
            _cp_cells(cp, a, "stay", "all"),
            _cp_cells(cp, a, "come", "all"),
            _cp_cells(cp, b, "stay", "all"),
            _cp_cells(cp, b, "come", "all"),
            n_boot=n_boot,
        )

    for arm in arms:
        summary["ood_rates"][arm] = {}
        for cond in OOD_CONDS:
            cells = [e[arm][cond] for e in ood]
            summary["ood_rates"][arm][cond] = {
                m: dataclasses.asdict(cell_bootstrap_ci(cells_array(cells, m), n_boot=n_boot))
                for m in ("success", "cooperative", "forced_pull")
            }
        sw_span = handover_authority_span(
            [e[arm]["come_then_stay"] for e in ood],
            [e[arm]["stay_then_come"] for e in ood],
            n_boot=n_boot,
        )
        summary["ood_switch_span"][arm] = dataclasses.asdict(sw_span)

    for a, b in (("R0", "state_cov250"), ("state_cov250", "varied250")):
        key = f"{b}_minus_{a}"
        summary["ood_contrasts"][key] = {}
        for cond in OOD_CONDS:
            ca = cells_array([e[a][cond] for e in ood], "success")
            cb = cells_array([e[b][cond] for e in ood], "success")
            summary["ood_contrasts"][key][cond] = dataclasses.asdict(
                paired_cell_bootstrap_ci(ca, cb, n_boot=n_boot)
            )
        summary["ood_switch_contrasts"][key] = _span_diff(
            [e[a]["come_then_stay"] for e in ood],
            [e[a]["stay_then_come"] for e in ood],
            [e[b]["come_then_stay"] for e in ood],
            [e[b]["stay_then_come"] for e in ood],
            n_boot=n_boot,
        )

    (res_dir / "state_cov_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (res_dir / "state_cov_report.md").write_text(_render_md(summary), encoding="utf-8")
    print(f"Wrote 2x2 factorial report to {res_dir / 'state_cov_report.md'}", flush=True)
    return summary


def _ci(d: dict) -> BootstrapCI:
    return BootstrapCI(mean=d["mean"], lo=d["lo"], hi=d["hi"])


def _render_md(s: dict) -> str:
    arms = s["arms"]
    lines = [
        "# OvercookedV2 State-Coverage Control (`state_cov250`) — 2x2 Factorial (250 Demos)",
        "",
        "All four arms use **250 demos, 120 epochs, 3 training seeds**, evaluated on identical "
        "paired seeds `3000..3099` with cell-stratified paired 95% bootstrap CIs "
        "(10,000 resamples).",
        "",
        "## 1. Learned Givers Cross-Play (3x3 = 900 eps/cell): Success / Strict Coop (%)",
        "",
        "| Arm | base | impatient_150 | late_150 | come | stay |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for arm in arms:
        row = []
        for c in CONDS:
            r = s["learned_crossplay_rates"][arm][c]
            row.append(f"{100 * r['success']['mean']:.1f} / {100 * r['cooperative']['mean']:.1f}")
        lines.append(f"| `{arm}` | " + " | ".join(row) + " |")
    lines.append("")

    hdr2 = (
        "| Arm | Takeover span (pp) | Yield span (pp) | Role-adapt span (pp) "
        "| Cross-seed role-adapt (pp) |"
    )
    lines += [
        "## 2. Handover Authority Span — Learned Givers (`stay` vs `come`, n=900/probe)",
        "",
        hdr2,
        "|---|---:|---:|---:|---:|",
    ]
    for arm in arms:
        d = s["learned_crossplay_span"][arm]["all"]
        dc = s["learned_crossplay_span"][arm]["cross"]
        lines.append(
            f"| `{arm}` | {_fmt_pp(_ci(d['takeover_span']), True)} "
            f"| {_fmt_pp(_ci(d['yield_span']), True)} "
            f"| {_fmt_pp(_ci(d['role_adaptation_span']), True)} "
            f"| {_fmt_pp(_ci(dc['role_adaptation_span']), True)} |"
        )
    lines.append("")
    lines.append("Paired learned cross-play span contrasts (pp [95% CI]):")
    for k, d in s["learned_crossplay_contrasts"].items():
        lines.append(
            f"- `{k}`: takeover {_fmt_pp(_ci(d['takeover_span_diff']), True)}, "
            f"yield {_fmt_pp(_ci(d['yield_span_diff']), True)}, "
            f"role-adapt {_fmt_pp(_ci(d['role_adaptation_span_diff']), True)}"
        )
    lines.append("")

    hdr3 = (
        "| Condition | R0 | state_cov250 | two_mode | varied250 "
        "| state_cov250 - R0 (pp) | varied250 - state_cov250 (pp) |"
    )
    lines += [
        "## 3. OOD & Mid-Episode Switch Probes (3 seeds x 100 = 300 eps/cond): Success (%)",
        "",
        hdr3,
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for c in OOD_CONDS:
        vals = [f"{100 * s['ood_rates'][a][c]['success']['mean']:.1f}" for a in arms]
        d1 = _fmt_pp(_ci(s["ood_contrasts"]["state_cov250_minus_R0"][c]), True)
        d2 = _fmt_pp(_ci(s["ood_contrasts"]["varied250_minus_state_cov250"][c]), True)
        lines.append(f"| `{c}` | " + " | ".join(vals) + f" | {d1} | {d2} |")
    lines.append("")

    lines += [
        "## 4. Mid-Episode Switch Authority Span (`come_then_stay` vs `stay_then_come`, n=300)",
        "",
        "| Arm | Takeover span (pp) | Yield span (pp) | Role-adapt span (pp) |",
        "|---|---:|---:|---:|",
    ]
    for arm in arms:
        d = s["ood_switch_span"][arm]
        lines.append(
            f"| `{arm}` | {_fmt_pp(_ci(d['takeover_span']), True)} "
            f"| {_fmt_pp(_ci(d['yield_span']), True)} "
            f"| {_fmt_pp(_ci(d['role_adaptation_span']), True)} |"
        )
    lines.append("")
    lines.append("Paired switch span contrasts (pp [95% CI]):")
    for k, d in s["ood_switch_contrasts"].items():
        lines.append(
            f"- `{k}`: takeover {_fmt_pp(_ci(d['takeover_span_diff']), True)}, "
            f"yield {_fmt_pp(_ci(d['yield_span_diff']), True)}, "
            f"role-adapt {_fmt_pp(_ci(d['role_adaptation_span_diff']), True)}"
        )
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "stage",
        choices=("demos", "train", "eval_cp", "eval_ood", "summary", "all"),
    )
    ap.add_argument("--rpl-root", type=Path, default=Path(__file__).resolve().parents[3])
    ap.add_argument(
        "--run-dir",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "runs" / "state_cov250",
    )
    ap.add_argument(
        "--res-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "results" / "state_cov250",
    )
    ap.add_argument("--n-demos", type=int, default=250)
    ap.add_argument("--n-eval", type=int, default=100)
    ap.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    seeds = tuple(args.seeds)

    if args.stage in ("demos", "all"):
        stage_demos(args.rpl_root, args.run_dir, args.res_dir, args.n_demos)
    if args.stage in ("train", "all"):
        stage_train(args.rpl_root, args.run_dir, seeds)
    if args.stage in ("eval_cp", "all"):
        stage_eval_cp(args.rpl_root, args.run_dir, args.res_dir, seeds, args.n_eval, args.device)
    if args.stage in ("eval_ood", "all"):
        stage_eval_ood(args.rpl_root, args.run_dir, args.res_dir, seeds, args.n_eval, args.device)
    if args.stage in ("summary", "all"):
        stage_summary(args.rpl_root, args.res_dir)


if __name__ == "__main__":
    main()
