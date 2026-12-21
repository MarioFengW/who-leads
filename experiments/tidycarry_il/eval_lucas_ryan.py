"""Unified Form 1, Form 2, and Zero-Shot Cross-Team Matrix: Lucas (IPPO) x Ryan (rolecarry PPO).

Uses Lucas's exact ``ModelSeat`` (VecNormalize + Reader + _obs + push) from
``scripts/tidycarry/cross_eval.py`` and Ryan's ``RoleCarryFocalPolicy``
(``src/who_leads/probes/rolecarry_adapter.py``) on the fixed spec-v3 ``TidyCarryEnv``.

Self-verifies Lucas's sanity check (C+C = 7/8, W4c+W4c = 8/8 on spec T1 scenes 0..7)
through this harness before running the full cross-team matrix.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = REPO_ROOT / "scripts"
TIDYCARRY_SCRIPTS = SCRIPTS_DIR / "tidycarry"
SRC_DIR = REPO_ROOT / "src"
for p in (str(SCRIPTS_DIR), str(TIDYCARRY_SCRIPTS), str(SRC_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

LUCAS_ROOT = REPO_ROOT / "runs" / "lucas_ckpts_1221" / "2026-12-21-ckpt-share"
RYAN_ROOT = REPO_ROOT / "runs" / "rolecarry_ryan" / "results" / "rolecarry" / "checkpoints"
RESULTS_ROOT = Path(__file__).resolve().parent / "results"
OUT_DIR = RESULTS_ROOT / "lucas_ryan"

LUCAS_MODELS: dict[str, Path] = {
    "LG_W4c_s1": LUCAS_ROOT / "LG_W4c_s1" / "model.zip",
    "LG_G2_s1": LUCAS_ROOT / "LG_G2_s1" / "model.zip",
    "plain_stackC_24M": (
        LUCAS_ROOT / "plain_stackC_24M" / "checkpoints" / "model_24000000_steps.zip"
    ),
}

RYAN_MODELS: dict[str, Path] = {
    "P3S_s72": RYAN_ROOT / "P3S_s72" / "final.pt",
    "P3S_s73": RYAN_ROOT / "P3S_s73" / "final.pt",
    "S2IB_s52": RYAN_ROOT / "S2IB_s52" / "final.pt",
    "S2IB_s53": RYAN_ROOT / "S2IB_s53" / "final.pt",
    "B640x4_s26": RYAN_ROOT / "B640x4_s26" / "final.pt",
    "B640x4_s27": RYAN_ROOT / "B640x4_s27" / "final.pt",
}

# Groups for the headline zero-shot cross-team matrix (played on both seat orders on spec T1 scenes)
CROSS_GROUPS: list[tuple[str, list[tuple[str, str]]]] = [
    (
        "Lucas G2 (adaptive) x Ryan P3S (adaptive)",
        [("lucas:LG_G2_s1", "ryan:P3S_s72"), ("lucas:LG_G2_s1", "ryan:P3S_s73")],
    ),
    (
        "Lucas W4c (adaptive) x Ryan P3S (adaptive)",
        [("lucas:LG_W4c_s1", "ryan:P3S_s72"), ("lucas:LG_W4c_s1", "ryan:P3S_s73")],
    ),
    (
        "Lucas G2 (adaptive) x Ryan S2IB (adaptive)",
        [("lucas:LG_G2_s1", "ryan:S2IB_s52"), ("lucas:LG_G2_s1", "ryan:S2IB_s53")],
    ),
    (
        "Lucas W4c (adaptive) x Ryan S2IB (adaptive)",
        [("lucas:LG_W4c_s1", "ryan:S2IB_s52"), ("lucas:LG_W4c_s1", "ryan:S2IB_s53")],
    ),
    (
        "Lucas plain (stackC) x Ryan P3S (adaptive)",
        [("lucas:plain_stackC_24M", "ryan:P3S_s72"), ("lucas:plain_stackC_24M", "ryan:P3S_s73")],
    ),
    (
        "Lucas G2 (adaptive) x Ryan B640x4 (rigid)",
        [("lucas:LG_G2_s1", "ryan:B640x4_s26"), ("lucas:LG_G2_s1", "ryan:B640x4_s27")],
    ),
    (
        "Lucas W4c (adaptive) x Ryan B640x4 (rigid)",
        [("lucas:LG_W4c_s1", "ryan:B640x4_s26"), ("lucas:LG_W4c_s1", "ryan:B640x4_s27")],
    ),
    (
        "Lucas plain (stackC) x Ryan B640x4 (rigid)",
        [
            ("lucas:plain_stackC_24M", "ryan:B640x4_s26"),
            ("lucas:plain_stackC_24M", "ryan:B640x4_s27"),
        ],
    ),
    (
        "Ref: Lucas G2 x Lucas W4c (cross-family)",
        [("lucas:LG_G2_s1", "lucas:LG_W4c_s1")],
    ),
    (
        "Ref: Lucas G2 x Lucas plain (stackC)",
        [("lucas:LG_G2_s1", "lucas:plain_stackC_24M")],
    ),
    (
        "Ref: Ryan P3S x Ryan P3S (cross-seed)",
        [("ryan:P3S_s72", "ryan:P3S_s73")],
    ),
    (
        "Ref: Ryan B640x4 x Ryan B640x4 (rigid)",
        [("ryan:B640x4_s26", "ryan:B640x4_s27")],
    ),
]


def _worker_init() -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    import torch

    torch.set_num_threads(1)


class _SeatWrapper:
    """Uniform seat interface matching cross_eval.py play() for Lucas, Ryan, and Scripted."""

    def __init__(self, spec: str, env_holder: list, mirrored: bool = False):
        self.spec = spec
        self.kind, self.name = spec.split(":", 1)
        self.mirrored = mirrored
        self.env_holder = env_holder
        if self.kind == "lucas":
            from cross_eval import ModelSeat

            self.impl = ModelSeat(str(LUCAS_MODELS[self.name]), mirrored=mirrored)
            self.cfg = self.impl.cfg
        elif self.kind == "ryan":
            from who_leads.probes.rolecarry_adapter import RoleCarryFocalPolicy

            self.impl = RoleCarryFocalPolicy(
                RYAN_MODELS[self.name], env_holder, device="cpu", mirrored=mirrored
            )
            self.cfg = None
        elif self.kind == "scripted":
            from who_leads.envs.tidycarry.partners import Scripted

            self.impl = Scripted(self.name)
            self.cfg = None
        else:
            raise ValueError(f"Unsupported seat spec: {spec!r}")
        self.seat_idx = 0

    def reset(self, env, seat_idx: int, rng) -> None:
        self.seat_idx = seat_idx
        if self.kind == "lucas":
            self.impl.reset(env, seat_idx, rng)
        elif self.kind == "ryan":
            self.impl.reset_for_scene(env.scene)
        else:
            self.impl.reset(env, seat_idx, rng)

    def act(self, env, o: np.ndarray) -> np.ndarray:
        if self.kind == "lucas":
            return np.asarray(self.impl.act(env, o), dtype=np.float32)
        if self.kind == "ryan":
            return np.asarray(self.impl.act_env(env, self.seat_idx), dtype=np.float32)
        return np.asarray(self.impl.act(env), dtype=np.float32)

    def push(self, obs: np.ndarray, act_clipped: np.ndarray) -> None:
        if self.kind == "lucas":
            self.impl.push(obs, act_clipped)


def _classify_phase(outcome: str, ep_time: float, reached_goal: bool) -> str:
    if outcome == "success":
        return "success"
    if outcome in ("detach", "drop", "collision") and ep_time <= 4.0:
        return "launch"
    if reached_goal:
        return "settle"
    return "pass"


def _play_ordered_pair(
    spec0: str,
    spec1: str,
    n_scenes: int,
    scene_mode: str = "spec",
    mirrored1: bool = False,
) -> list[dict]:
    from train_ppo import _obs, eval_scenes, run_params, task_of

    from who_leads.envs.tidycarry.env import TidyCarryEnv
    from who_leads.envs.tidycarry.params import Params
    from who_leads.envs.tidycarry.scene import scene_from_seed
    from who_leads.metrics.symmetry import chosen_side, time_to_agree

    # Build seats and spec-v3 env matching cross_eval.py
    env_holder: list = []
    s0 = _SeatWrapper(spec0, env_holder, mirrored=False)
    s1 = _SeatWrapper(spec1, env_holder, mirrored=mirrored1)
    cfg = s0.cfg or s1.cfg
    params = run_params(cfg, "spec") if cfg is not None else Params()
    env = TidyCarryEnv(task_of("T1"), params, record=False)
    env_holder.append(env)
    # Refresh params on Ryan adapters if needed
    for s in (s0, s1):
        if s.kind == "ryan":
            s.impl.params = env.params
            s.impl.features.params = env.params

    if scene_mode == "spec":
        scenes = list(eval_scenes("T1", n_scenes, params, scenes="spec"))
    else:
        scenes = [scene_from_seed("T1", 2000 + i, params) for i in range(n_scenes)]

    rng = np.random.default_rng(1234)
    rows: list[dict] = []
    goal_r = float(params.success_radius)

    for idx, sc in enumerate(scenes):
        obs, _ = env.reset(scene=sc)
        s0.reset(env, 0, rng)
        s1.reset(env, 1, rng)
        bar_xy: list[np.ndarray] = []
        forces: list[np.ndarray] = []
        dts: list[float] = []
        reached_goal = False
        info = {"outcome": "timeout"}

        while True:
            raw = env.raw_state()
            bxy = raw["bar_pos"][:2].copy()
            bar_xy.append(bxy)
            if float(np.hypot(*(bxy - raw["goal"]))) <= goal_r:
                reached_goal = True
            o = _obs(env, obs)
            a0 = s0.act(env, o)
            a1 = s1.act(env, o)
            act = np.stack([a0, a1], axis=0).astype(np.float32)
            obs, _, term, trunc, info = env.step(act)
            clipped = np.clip(act, -1.0, 1.0)
            s0.push(obs, clipped)
            s1.push(obs, clipped)
            forces.append(env.wrenches()[:, :3].copy())
            dts.append(float(env.step_dt))
            if term or trunc:
                break

        outcome = str(info.get("outcome", "timeout"))
        phase = _classify_phase(outcome, float(env.time), reached_goal)
        side = None
        if env.scene.obstacles:
            side = chosen_side(
                np.asarray(bar_xy),
                env.scene.start_center,
                env.scene.goal,
                env.scene.obstacles[0].center,
            )
        tta = time_to_agree(np.asarray(forces), np.asarray(dts), axes=(0, 1)) if forces else None
        rows.append(
            {
                "scene_idx": idx,
                "seed": int(sc.seed),
                "seat0": spec0,
                "seat1": f"mirror:{spec1}" if mirrored1 else spec1,
                "success": outcome == "success",
                "outcome": outcome,
                "phase": phase,
                "time": round(float(env.time), 2),
                "chosen_side": side,
                "agreed": tta is not None,
                "time_to_agree_s": tta,
            }
        )
    return rows


def _eval_lucas_probes_and_form2(name: str, n_probe: int, n_sym: int) -> dict:
    t0 = time.time()
    from eval_tidycarry_probes import eval_form1_probes

    from who_leads.envs.tidycarry.partners import STYLES
    from who_leads.metrics.symmetry import SymmetryEpisode, summarize_symmetry

    spec = f"sb3:{LUCAS_MODELS[name]}"
    f1 = eval_form1_probes(spec, n_seeds=n_probe, device="cpu")

    # Form 2 on matched seeds 2000..2023 using exact ModelSeat play loop
    f2_summary = {}
    f2_phases = {}
    partners = [("self", f"lucas:{name}", False), ("mirror_self", f"lucas:{name}", True)] + [
        (st, f"scripted:{st}", False) for st in STYLES
    ]
    for pname, pspec, is_mir in partners:
        rows = _play_ordered_pair(
            f"lucas:{name}", pspec, n_scenes=n_sym, scene_mode="seeds2000", mirrored1=is_mir
        )
        eps = [
            SymmetryEpisode(
                seed=r["seed"],
                success=r["success"],
                outcome=r["outcome"],
                chosen_side=r["chosen_side"],
                agreed=r["agreed"],
                time_to_agree_s=r["time_to_agree_s"],
            )
            for r in rows
        ]
        f2_summary[pname] = asdict(summarize_symmetry(eps, n_boot=5000, seed=0))
        f2_phases[pname] = dict(Counter(r["phase"] for r in rows))

    return {
        "name": name,
        "elapsed_s": round(time.time() - t0, 1),
        "form1_probes": f1,
        "form2_symmetry": f2_summary,
        "form2_phases": f2_phases,
    }


def _eval_cross_job(task: tuple[str, str, str, int]) -> dict:
    group, s0, s1, n_scenes = task
    t0 = time.time()
    rows = _play_ordered_pair(s0, s1, n_scenes=n_scenes, scene_mode="spec")
    from who_leads.metrics.symmetry import SymmetryEpisode, summarize_symmetry

    eps = [
        SymmetryEpisode(
            seed=r["seed"],
            success=r["success"],
            outcome=r["outcome"],
            chosen_side=r["chosen_side"],
            agreed=r["agreed"],
            time_to_agree_s=r["time_to_agree_s"],
        )
        for r in rows
    ]
    return {
        "group": group,
        "seat0": s0,
        "seat1": s1,
        "n": len(rows),
        "success": sum(r["success"] for r in rows),
        "outcomes": dict(Counter(r["outcome"] for r in rows)),
        "phases": dict(Counter(r["phase"] for r in rows)),
        "summary": asdict(summarize_symmetry(eps, n_boot=5000, seed=0)),
        "elapsed_s": round(time.time() - t0, 1),
        "episodes": rows,
    }


def _fmt_ci(ci: list[float], pct: bool = False) -> str:
    if not ci or any(np.isnan(x) for x in ci):
        return "n/a"
    if pct:
        return f"{100 * ci[0]:.1f}% [{100 * ci[1]:.1f}, {100 * ci[2]:.1f}]"
    return f"{ci[0]:+.2f} [{ci[1]:+.2f}, {ci[2]:+.2f}]"


def _write_report(lucas_f12: dict[str, dict], ordered_results: list[dict], n_spec: int) -> None:
    from who_leads.metrics.symmetry import SymmetryEpisode, summarize_symmetry

    # Aggregate by group (both seat orders pooled)
    by_group: dict[str, list[dict]] = {}
    for r in ordered_results:
        by_group.setdefault(r["group"], []).append(r)

    group_agg: dict[str, dict] = {}
    for grp, _ in CROSS_GROUPS:
        items = by_group.get(grp, [])
        if not items:
            continue
        eps = [
            SymmetryEpisode(
                seed=e["seed"],
                success=e["success"],
                outcome=e["outcome"],
                chosen_side=e["chosen_side"],
                agreed=e["agreed"],
                time_to_agree_s=e["time_to_agree_s"],
            )
            for it in items
            for e in it["episodes"]
        ]
        phases = Counter()
        outcomes = Counter()
        for it in items:
            phases.update(it["phases"])
            outcomes.update(it["outcomes"])
        group_agg[grp] = {
            "n_ordered_pairs": len(items),
            "n_episodes": len(eps),
            "success": sum(e.success for e in eps),
            "summary": asdict(summarize_symmetry(eps, n_boot=10000, seed=0)),
            "phases": dict(phases),
            "outcomes": dict(outcomes),
        }

    payload = {
        "n_spec_scenes_per_ordered_pair": n_spec,
        "lucas_form1_form2": lucas_f12,
        "cross_groups": group_agg,
        "ordered_pairs": [
            {k: v for k, v in r.items() if k != "episodes"} for r in ordered_results
        ],
    }
    (OUT_DIR / "lucas_ryan_summary.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )

    lines = [
        "# Lucas (IPPO) x Ryan (`rolecarry` PPO) Zero-Shot Cross-Family Evaluation",
        "",
        "Loaded Lucas checkpoints via `cross_eval.ModelSeat` (`VecNormalize` + `Reader` + `_obs` "
        "+ `push`) and Ryan checkpoints via `RoleCarryFocalPolicy` on spec-v3 `TidyCarryEnv`.",
        "",
        "## 1. Lucas Checkpoints on Form 1 (`ProbeTidyCarry`, 1 N, 20 seeds) "
        "& Form 2 (T1, 24 seeds)",
        "",
        "| Lucas Model | Auth pass | Auth assrt | Span [95% CI] | Yield (%) | "
        "Switch ph2 (%) | self | mirror | easy | firm | mild | changer | side_bias |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name in ("plain_stackC_24M", "LG_W4c_s1", "LG_G2_s1"):
        r = lucas_f12[name]
        f1 = r["form1_probes"]
        f2 = r["form2_symmetry"]
        sb = f2["self"]["side_bias"]
        sb_s = f"{sb:.2f}" if sb is not None and not np.isnan(sb) else "n/a"
        s_self = 100 * f2["self"]["success_rate"][0]
        s_mir = 100 * f2["mirror_self"]["success_rate"][0]
        s_easy = 100 * f2["easy"]["success_rate"][0]
        s_firm = 100 * f2["firm"]["success_rate"][0]
        s_mild = 100 * f2["mild"]["success_rate"][0]
        s_chg = 100 * f2["changer"]["success_rate"][0]
        lines.append(
            f"| `{name}` | {f1['authority_passive'][0]:.2f} | {f1['authority_assertive'][0]:.2f} "
            f"| {_fmt_ci(f1['authority_span'])} | {100 * f1['yield_rate']:.1f} "
            f"| {100 * f1['switch_yield_rate_phase2']:.1f} "
            f"| {s_self:.1f}% | {s_mir:.1f}% | {s_easy:.1f}% | {s_firm:.1f}% "
            f"| {s_mild:.1f}% | {s_chg:.1f}% | {sb_s} |"
        )

    lines += [
        "",
        f"## 2. Zero-Shot Cross-Team Matrix on Spec T1 Scenes ({n_spec} scenes x both seat orders)",
        "",
        "| Pairing Group | Episodes | Success | Rate [95% CI] | Side bias | "
        "Failure phases (launch / pass / settle) | Outcomes |",
        "|---|---:|---:|---:|---:|---|---|",
    ]
    for grp, info in group_agg.items():
        ph = info["phases"]
        ph_s = f"{ph.get('launch', 0)} / {ph.get('pass', 0)} / {ph.get('settle', 0)}"
        oc_s = ", ".join(
            f"{k}:{v}" for k, v in sorted(info["outcomes"].items(), key=lambda kv: -kv[1])
        )
        sb = info["summary"]["side_bias"]
        sb_s = f"{sb:.2f}" if sb is not None and not np.isnan(sb) else "n/a"
        lines.append(
            f"| {grp} | {info['n_episodes']} | {info['success']} "
            f"| {_fmt_ci(info['summary']['success_rate'], pct=True)} | {sb_s} | {ph_s} | {oc_s} |"
        )

    lines += [
        "",
        f"## 3. Per-Ordered-Pair Breakdown (seat0 vs seat1, n={n_spec} spec T1 scenes each)",
        "",
        "| Seat 0 | Seat 1 | Succ / n | Rate | launch / pass / settle | Outcomes |",
        "|---|---|---:|---:|---|---|",
    ]
    for r in ordered_results:
        ph = r["phases"]
        ph_s = f"{ph.get('launch', 0)} / {ph.get('pass', 0)} / {ph.get('settle', 0)}"
        oc_s = ", ".join(
            f"{k}:{v}" for k, v in sorted(r["outcomes"].items(), key=lambda kv: -kv[1])
        )
        lines.append(
            f"| `{r['seat0']}` | `{r['seat1']}` | {r['success']}/{r['n']} "
            f"| {100 * r['success'] / r['n']:.1f}% | {ph_s} | {oc_s} |"
        )

    rep_path = RESULTS_ROOT / "lucas_ryan_cross_report.md"
    rep_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {rep_path}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-spec", type=int, default=32)
    ap.add_argument("--n-probe", type=int, default=20)
    ap.add_argument("--n-sym", type=int, default=24)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--skip-sanity", action="store_true")
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t_all = time.time()

    # Step 1: Harness self-check matching Lucas's exact requirement (C+C=7/8, W4c+W4c=8/8)
    if not args.skip_sanity:
        print(
            "[Sanity] Verifying harness on spec T1 n=8 (expect C+C=7/8, W4c+W4c=8/8)...",
            flush=True,
        )
        r_cc = _play_ordered_pair("lucas:plain_stackC_24M", "lucas:plain_stackC_24M", 8, "spec")
        r_ww = _play_ordered_pair("lucas:LG_W4c_s1", "lucas:LG_W4c_s1", 8, "spec")
        sc_cc = sum(r["success"] for r in r_cc)
        sc_ww = sum(r["success"] for r in r_ww)
        print(f"  Harness sanity: C+C = {sc_cc}/8, W4c+W4c = {sc_ww}/8", flush=True)
        if sc_cc != 7 or sc_ww != 8:
            raise RuntimeError(f"Sanity mismatch: got C+C={sc_cc}/8, W4c+W4c={sc_ww}/8")

    # Step 2: Lucas Form 1 (ProbeTidyCarry) + Form 2 (T1 scripted) in parallel
    print(
        f"[Lucas F1+F2] Evaluating 3 Lucas models across {min(3, args.workers)} workers...",
        flush=True,
    )
    lucas_f12: dict[str, dict] = {}
    with ProcessPoolExecutor(max_workers=min(3, args.workers), initializer=_worker_init) as ex:
        futs = {
            ex.submit(_eval_lucas_probes_and_form2, name, args.n_probe, args.n_sym): name
            for name in LUCAS_MODELS
        }
        for fut in as_completed(futs):
            res = fut.result()
            lucas_f12[res["name"]] = res
            f1 = res["form1_probes"]
            f2 = res["form2_symmetry"]
            print(
                f"  done {res['name']:18s} ({res['elapsed_s']:5.1f}s) "
                f"span={f1['authority_span'][0]:+.2f} yield={100 * f1['yield_rate']:4.0f}% "
                f"| self={100 * f2['self']['success_rate'][0]:.0f}% "
                f"easy={100 * f2['easy']['success_rate'][0]:.0f}% "
                f"firm={100 * f2['firm']['success_rate'][0]:.0f}%",
                flush=True,
            )

    # Step 3: Ordered cross-team pairs (both seat orders) on spec T1 scenes
    tasks = []
    for grp, pairs in CROSS_GROUPS:
        for a, b in pairs:
            tasks.append((grp, a, b, args.n_spec))
            tasks.append((grp, b, a, args.n_spec))

    print(
        f"[Cross-Team] Launching {len(tasks)} ordered pairs (n={args.n_spec} spec T1 each) "
        f"across {args.workers} workers...",
        flush=True,
    )
    ordered_results: list[dict] = []
    with ProcessPoolExecutor(max_workers=args.workers, initializer=_worker_init) as ex:
        futs = {ex.submit(_eval_cross_job, t): t for t in tasks}
        for fut in as_completed(futs):
            res = fut.result()
            ordered_results.append(res)
            ph = res["phases"]
            print(
                f"  done {res['seat0']:24s} x {res['seat1']:24s} ({res['elapsed_s']:5.1f}s) "
                f"-> {res['success']:2d}/{res['n']} ({100 * res['success'] / res['n']:5.1f}%) "
                f"[L:{ph.get('launch', 0)} P:{ph.get('pass', 0)} S:{ph.get('settle', 0)}]",
                flush=True,
            )

    # Preserve deterministic order matching tasks
    order_map = {(g, a, b): i for i, (g, a, b, _) in enumerate(tasks)}
    ordered_results.sort(key=lambda r: order_map[(r["group"], r["seat0"], r["seat1"])])

    _write_report(lucas_f12, ordered_results, args.n_spec)
    print(f"[Lucas x Ryan] Complete in {time.time() - t_all:.1f}s", flush=True)


if __name__ == "__main__":
    main()
