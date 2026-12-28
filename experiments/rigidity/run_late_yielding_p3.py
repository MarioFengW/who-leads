"""Overnight Propuesta 2b + Propuesta 3 suite (resumable, 3 seeds, paired 95% CIs).

Tests three clean hypotheses at matched 250-demo budget (exact round0_bar_s{0,1,2} cfg):
1. ``state_cov_yz250`` (Propuesta 2b — clean OvercookedV2 control):
   Orthogonal 3D workspace coverage ``dy, dz ~ U[-0.04, +0.04]`` with fixed nominal
   initiative (``dx = 0, delay = 0``) and NO receiver approach excursion, eliminating the
   learned-giver OOD confound seen with approach excursions in ``state_cov250``.
2. ``varied250_obs_yield`` & ``varied250_obs_yield_w2`` (Propuesta 3A — zero-retrain):
   Observable-only compliance yield wrapper around ``varied250`` (uses ONLY the 27D state,
   NO privileged simulator contacts), with sustained grasp check and patience timeout so it
   waits for ``late_150`` / ``delay200`` without breaking ``come`` or deadlocking on ``stay``.
3. ``varied250_clamp`` (Propuesta 3B — release-boundary chunk clamping, Learning to Assist):
   Same 250 ``varied250`` demos, same 27D state, same 120 epochs, ZERO test-time wrapper.
   For every demo where the giver opens at ``release_t``, chunks starting while holding
   (``grasp_t <= t < release_t``) clamp future targets to ``release_t - 1`` so chunks never
   leak post-release withdrawal before the giver opens.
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
import torch.nn as nn
import yaml
from bimanual_chunk.coplay import (
    ImpatientGiver,
    LateReleaseGiver,
    collect_pair_demos,
    load_learned_arm,
    role_view,
    run_pair_episode,
)
from bimanual_chunk.coplay.crossplay import ACT1_CONDS, CONDS, SEEDS, slim
from bimanual_chunk.coplay.ood import OOD_CONDS, make_ood_giver
from bimanual_chunk.env import BAR, HandoverEEEnv, ResponsiveGiverExpert
from bimanual_chunk.env.profiles import sample_training_profile
from bimanual_chunk.eval import train_state_act
from bimanual_chunk.policies import StateACT
from bimanual_chunk.policies.act import ACT_DIM, PARTNER_DIM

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
WRAP = {
    "base": lambda g: g,
    "impatient_150": lambda g: ImpatientGiver(g, 150),
    "late_150": lambda g: LateReleaseGiver(g, 150),
}


class ObservableYieldWrapper:
    """Zero-privilege compliance yield wrapper using ONLY observable state fields.

    Unlike ``KnobReceiver(hold=True)`` (which reads privileged simulator contacts and holds
    indefinitely from the first tick ``left_grip < 0.75``), this wrapper:
    1. Waits for a sustained closed receiver grasp near the bar (``left_grip_cmd < 0.5``,
       ``left_grip < 0.70``, ``||left_ee - handover|| < 0.18`` for ``stable_ticks`` steps)
       while the giver is still holding (``right_grip < 0.72`` and giver near bar).
    2. Holds the stabilized grasp pose until EITHER the giver opens (``right_grip > 0.72``),
       OR the giver withdraws (``||right_ee - handover|| > 0.14``), OR ``max_hold`` steps
       elapse (patience timeout so the receiver still takes over on ``stay`` givers).
    """

    def __init__(
        self,
        base,
        warp: float = 1.0,
        stable_ticks: int = 3,
        max_hold: int = 260,
        open_thresh: float = 0.72,
    ):
        self.base = base
        self.warp = float(warp)
        self.stable_ticks = int(stable_ticks)
        self.max_hold = int(max_hold)
        self.open_thresh = float(open_thresh)
        self.reset()

    def reset(self) -> None:
        self.base.reset()
        self.acc = 0.0
        self.lifted = False
        self.grasp_streak = 0
        self.hold_pose: np.ndarray | None = None
        self.hold_steps = 0
        self.hold_done = False

    def __call__(self, obs: dict) -> np.ndarray:
        a = np.asarray(self.base(obs), dtype=np.float64)
        self.acc += self.warp - 1.0
        skip = int(self.acc)
        self.acc -= skip
        self.base.idx += skip

        if self.hold_done:
            return a

        handover = obs["handover_xyz"]
        giver_dist = float(np.linalg.norm(obs["right_ee_pos"] - handover))
        rec_dist = float(np.linalg.norm(obs["left_finger_mid"] - handover))
        if handover[2] > 0.14 and giver_dist < 0.18:
            self.lifted = True

        giver_holding = (obs["right_grip"] < self.open_thresh) and (giver_dist < 0.14)

        if self.hold_pose is None:
            rec_closed = (
                self.lifted
                and (obs["left_grip_cmd"] < 0.5)
                and (obs["left_grip"] < 0.72)
                and (rec_dist < 0.08)
            )
            self.grasp_streak = self.grasp_streak + 1 if rec_closed else 0
            if self.grasp_streak >= self.stable_ticks and giver_holding:
                self.hold_pose = a[:7].copy()
                self.hold_steps = 0
            return a

        self.hold_steps += 1
        if (not giver_holding) or (self.hold_steps >= self.max_hold):
            self.hold_done = True
            return a
        return np.concatenate([self.hold_pose, [0.0]])


def _cfg_of(rpl_root: Path, seed: int) -> dict:
    p = rpl_root / "final-project-come-stay" / "configs" / f"round0_bar_s{seed}.yaml"
    return yaml.safe_load(p.read_text(encoding="utf-8"))


def _make_env(cfg: dict) -> HandoverEEEnv:
    return HandoverEEEnv(
        max_steps=cfg["max_steps"], sustained_hold_steps=cfg["sustained_hold_steps"], obj=BAR
    )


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


def _varied250_ckpt(rpl_root: Path, seed: int) -> Path:
    suffix = "" if seed == 0 else f"_s{seed}"
    return (
        rpl_root
        / "final-project-sensing"
        / "runs"
        / "come_stay"
        / f"varied250{suffix}"
        / "receiver.pt"
    )


def _eval_arm(
    rpl_root: Path,
    arm_name: str,
    make_receiver_fn,
    res_dir: Path,
    seeds: tuple[int, ...],
    n_eval: int,
    device: str,
) -> None:
    cp_dir = res_dir / arm_name / "crossplay"
    ood_dir = res_dir / arm_name / "ood"
    cp_dir.mkdir(parents=True, exist_ok=True)
    ood_dir.mkdir(parents=True, exist_ok=True)

    for r_seed in seeds:
        cfg = _cfg_of(rpl_root, r_seed)
        env = _make_env(cfg)
        eval_seeds = range(cfg["eval_seed_start"], cfg["eval_seed_start"] + n_eval)

        cp_file = cp_dir / f"eval_r{r_seed}.json"
        if cp_file.exists():
            print(f"[{arm_name} cp r{r_seed}] skip", flush=True)
        else:
            rec = make_receiver_fn(r_seed, cfg["exec_h"], device)
            t0 = time.time()
            res: dict = {arm_name: {}}
            for g in SEEDS:
                res[arm_name][g] = {}
                for cond in CONDS:
                    giver = _load_giver(rpl_root, cond, g, cfg["exec_h"], device)
                    rows = [slim(run_pair_episode(env, giver, rec, s)) for s in eval_seeds]
                    res[arm_name][g][cond] = rows
                    succ = 100.0 * np.mean([r["success"] for r in rows])
                    coop = 100.0 * np.mean(
                        [r["success"] and r["handover_strict"] == "cooperative" for r in rows]
                    )
                    print(
                        f"[{arm_name} cp r{r_seed} g{g} {cond}] succ={succ:.0f}% "
                        f"coop={coop:.0f}% ({time.time() - t0:.0f}s)",
                        flush=True,
                    )
            cp_file.write_text(json.dumps(res), encoding="utf-8")

        ood_file = ood_dir / f"eval_r{r_seed}.json"
        if ood_file.exists():
            print(f"[{arm_name} ood r{r_seed}] skip", flush=True)
        else:
            rec = make_receiver_fn(r_seed, cfg["exec_h"], device)
            t0 = time.time()
            res_ood: dict = {arm_name: {}}
            for cond in OOD_CONDS:
                rows = [
                    slim(run_pair_episode(env, make_ood_giver(cond), rec, s)) for s in eval_seeds
                ]
                res_ood[arm_name][cond] = rows
                succ = 100.0 * np.mean([r["success"] for r in rows])
                coop = 100.0 * np.mean(
                    [r["success"] and r["handover_strict"] == "cooperative" for r in rows]
                )
                print(
                    f"[{arm_name} ood r{r_seed} {cond}] succ={succ:.0f}% "
                    f"coop={coop:.0f}% ({time.time() - t0:.0f}s)",
                    flush=True,
                )
            ood_file.write_text(json.dumps(res_ood), encoding="utf-8")


# --- Stage 1: Clean orthogonal spatial state-coverage control (state_cov_yz250) ---


def run_state_cov_yz(
    rpl_root: Path, run_root: Path, res_dir: Path, seeds: tuple[int, ...], n_eval: int, device: str
) -> None:
    run_dir = run_root / "state_cov_yz250"
    run_dir.mkdir(parents=True, exist_ok=True)
    demo_path = run_dir / "demos.pkl"
    cfg0 = _cfg_of(rpl_root, 0)

    if demo_path.exists():
        demos = pickle.loads(demo_path.read_bytes())
        print(f"[state_cov_yz250] loaded {len(demos)} demos", flush=True)
    else:
        def yz_giver_factory(rng: np.random.Generator, attempt: int):
            dy = float(rng.uniform(YZ_LOW, YZ_HIGH))
            dz = float(rng.uniform(YZ_LOW, YZ_HIGH))
            return ResponsiveGiverExpert(
                inject_noise=False, obj=BAR, meet_offset=np.array([0.0, dy, dz], dtype=np.float64)
            )

        def wide_sampler(rng: np.random.Generator, attempt: int):
            return dataclasses.replace(sample_training_profile(rng, attempt), **WIDE)

        demos = collect_pair_demos(
            n_target=250,
            seed_start=cfg0["demo_seed_start"],
            max_steps=cfg0["max_steps"],
            sustained_hold_steps=cfg0["sustained_hold_steps"],
            obj=BAR,
            profile_sampler=wide_sampler,
            giver_factory=yz_giver_factory,
        )
        demo_path.write_bytes(pickle.dumps(demos))

    rec_demos = role_view(demos, "receiver")
    for seed in seeds:
        ck = run_dir / f"receiver_s{seed}.pt"
        if ck.exists():
            print(f"[state_cov_yz250 train s{seed}] skip", flush=True)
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
        print(f"[state_cov_yz250 train s{seed}] saved ({time.time() - t0:.1f}s)", flush=True)

    _eval_arm(
        rpl_root,
        "state_cov_yz250",
        lambda s, h, dev: load_learned_arm(run_dir / f"receiver_s{s}.pt", "receiver", h, dev),
        res_dir,
        seeds,
        n_eval,
        device,
    )


# --- Stage 2: Propuesta 3A (Zero-retrain observable compliance yield wrappers) ---


def run_obs_yield(
    rpl_root: Path, res_dir: Path, seeds: tuple[int, ...], n_eval: int, device: str
) -> None:
    _eval_arm(
        rpl_root,
        "varied250_obs_yield",
        lambda s, h, dev: ObservableYieldWrapper(
            load_learned_arm(_varied250_ckpt(rpl_root, s), "receiver", h, dev), warp=1.0
        ),
        res_dir,
        seeds,
        n_eval,
        device,
    )
    _eval_arm(
        rpl_root,
        "varied250_obs_yield_w2",
        lambda s, h, dev: ObservableYieldWrapper(
            load_learned_arm(_varied250_ckpt(rpl_root, s), "receiver", h, dev), warp=2.0
        ),
        res_dir,
        seeds,
        n_eval,
        device,
    )


# --- Stage 3: Propuesta 3B (Release-boundary chunk clamping, Learning to Assist) ---


def _build_clamped_dataset(
    demos: list[dict], hist_len: int, chunk_k: int, early_stride: int = 4, handover_stride: int = 2
):
    all_s = np.concatenate([d["receiver"]["states"] for d in demos], axis=0)
    all_a = np.concatenate([d["receiver"]["actions"] for d in demos], axis=0)
    all_p = np.concatenate([d["receiver"]["partners"] for d in demos], axis=0)
    s_mean = all_s.mean(axis=0).astype(np.float32)
    s_std = (all_s.std(axis=0) + 1e-6).astype(np.float32)
    a_mean = all_a.mean(axis=0).astype(np.float32)
    a_std = (all_a.std(axis=0) + 1e-6).astype(np.float32)
    p_mean = all_p.mean(axis=0).astype(np.float32)
    p_std = (all_p.std(axis=0) + 1e-6).astype(np.float32)

    xs, yas, yps = [], [], []
    clamped_chunks = 0
    for d in demos:
        s_raw = d["receiver"]["states"]
        s_norm = (s_raw - s_mean) / s_std
        a_norm = (d["receiver"]["actions"] - a_mean) / a_std
        p_norm = (d["receiver"]["partners"] - p_mean) / p_std
        total_t = len(s_norm)
        grasp_t = d.get("receiver_grasp_step")
        # Observable release boundary: first step >= grasp_t where measured right_grip > 0.72
        release_t = None
        if grasp_t is not None:
            rg = s_raw[:, 15]
            for tt in range(int(grasp_t), total_t):
                if rg[tt] > 0.72:
                    release_t = tt
                    break

        for t in range(total_t):
            if t < 160 and (t % early_stride != 0):
                continue
            if t >= 160 and (t % handover_stride != 0):
                continue
            idxs = [max(0, t - hist_len + 1 + i) for i in range(hist_len)]
            xs.append(s_norm[idxs])

            # Clamp chunk target horizon at release_t - 1 when receiver is holding pre-release
            in_hold = (
                grasp_t is not None
                and release_t is not None
                and int(grasp_t) <= t < int(release_t)
            )
            max_tk = int(release_t) - 1 if in_hold else (total_t - 1)
            if in_hold and (t + chunk_k) > int(release_t):
                clamped_chunks += 1

            a_chunk = np.zeros((chunk_k, ACT_DIM), dtype=np.float32)
            p_chunk = np.zeros((chunk_k, PARTNER_DIM), dtype=np.float32)
            for k in range(chunk_k):
                tk = min(max_tk, t + k)
                a_chunk[k] = a_norm[tk]
                p_chunk[k] = p_norm[tk]
            yas.append(a_chunk)
            yps.append(p_chunk)

    print(
        f"[clamp-dataset] samples={len(xs)}, clamped_hold_chunks={clamped_chunks}",
        flush=True,
    )
    norm = {
        "s_mean": s_mean,
        "s_std": s_std,
        "a_mean": a_mean,
        "a_std": a_std,
        "p_mean": p_mean,
        "p_std": p_std,
    }
    return (
        torch.from_numpy(np.asarray(xs, dtype=np.float32)),
        torch.from_numpy(np.asarray(yas, dtype=np.float32)),
        torch.from_numpy(np.asarray(yps, dtype=np.float32)),
        norm,
    )


def _train_clamped(demos: list[dict], cfg: dict, device: str):
    seed = int(cfg["train_seed"])
    torch.manual_seed(seed)
    np.random.seed(seed)
    dev = torch.device(device)

    x_all, ya_all, yp_all, norm = _build_clamped_dataset(
        demos, hist_len=cfg["hist_len"], chunk_k=cfg["chunk_k"]
    )
    n_samples = len(x_all)
    model = StateACT(**{k: cfg[k] for k in TRAIN_KEYS}).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=1e-4)
    epochs = int(cfg["epochs"])
    batch_size = int(cfg["batch_size"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    loss_fn = nn.SmoothL1Loss()

    t0 = time.time()
    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n_samples)
        tot_a = tot_p = 0.0
        nb = 0
        for i in range(0, n_samples, batch_size):
            idx = perm[i : i + batch_size]
            xb = x_all[idx].to(dev)
            yab = ya_all[idx].to(dev)
            ypb = yp_all[idx].to(dev)
            pa, pp = model(xb)
            la = loss_fn(pa, yab)
            lp = loss_fn(pp, ypb)
            loss = la + 0.5 * lp
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot_a += float(la.item())
            tot_p += float(lp.item())
            nb += 1
        sched.step()
        if ep in (1, epochs // 2, epochs) or ep % 20 == 0:
            print(
                f"  [clamp s{seed}] ep {ep:3d}/{epochs}: act={tot_a / nb:.4f} "
                f"partner={tot_p / nb:.4f} ({time.time() - t0:.1f}s)",
                flush=True,
            )
    model.eval()
    return model, norm


def run_clamp(
    rpl_root: Path, run_root: Path, res_dir: Path, seeds: tuple[int, ...], n_eval: int, device: str
) -> None:
    run_dir = run_root / "varied250_clamp"
    run_dir.mkdir(parents=True, exist_ok=True)
    v_demo_path = (
        rpl_root / "final-project-sensing" / "runs" / "come_stay" / "varied250" / "demos.pkl"
    )
    demos = pickle.loads(v_demo_path.read_bytes())

    for seed in seeds:
        ck = run_dir / f"receiver_s{seed}.pt"
        if ck.exists():
            print(f"[varied250_clamp train s{seed}] skip", flush=True)
            continue
        cfg = _cfg_of(rpl_root, seed)
        t0 = time.time()
        model, norm = _train_clamped(demos, cfg, device)
        torch.save(
            {"state": model.state_dict(), "norm": norm, "cfg": cfg, "role": "receiver"}, ck
        )
        print(f"[varied250_clamp train s{seed}] saved ({time.time() - t0:.1f}s)", flush=True)

    _eval_arm(
        rpl_root,
        "varied250_clamp",
        lambda s, h, dev: load_learned_arm(run_dir / f"receiver_s{s}.pt", "receiver", h, dev),
        res_dir,
        seeds,
        n_eval,
        device,
    )


# --- Consolidated Summary ---


def _fmt_pp(ci: BootstrapCI, signed: bool = False) -> str:
    s = "+" if signed else ""
    return f"{100 * ci.mean:{s}.1f} [{100 * ci.lo:{s}.1f}, {100 * ci.hi:{s}.1f}]"


def _ci(d: dict) -> BootstrapCI:
    return BootstrapCI(mean=d["mean"], lo=d["lo"], hi=d["hi"])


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


def run_summary(rpl_root: Path, res_dir: Path, n_boot: int = 10_000) -> dict:
    # Load existing baseline arms from final-project-come-stay + state_cov250
    cp: dict = {s: {} for s in SEEDS}
    ood: list[dict] = [{} for _ in SEEDS]
    base_cp_dir = rpl_root / "final-project-come-stay" / "runs" / "crossplay"
    base_ood_dir = rpl_root / "final-project-come-stay" / "runs" / "ood"
    for s in SEEDS:
        for f in sorted(base_cp_dir.glob(f"eval_r{s}*.json")):
            for arm, gd in json.loads(f.read_text(encoding="utf-8")).items():
                cp[s][arm] = {int(g): v for g, v in gd.items()}
        ood[s].update(json.loads((base_ood_dir / f"eval_r{s}.json").read_text(encoding="utf-8")))

    # Add state_cov250 if present
    sc_dir = res_dir.parent / "state_cov250"
    if (sc_dir / "crossplay" / "eval_r2.json").exists():
        for s in SEEDS:
            d = json.loads((sc_dir / "crossplay" / f"eval_r{s}.json").read_text(encoding="utf-8"))
            cp[s]["state_cov250"] = {int(g): v for g, v in d["state_cov250"].items()}
            d2 = json.loads((sc_dir / "ood" / f"eval_r{s}.json").read_text(encoding="utf-8"))
            ood[s]["state_cov250"] = d2["state_cov250"]

    # Add overnight arms if completed
    new_arms = (
        "state_cov_yz250",
        "varied250_obs_yield",
        "varied250_obs_yield_w2",
        "varied250_clamp",
    )
    present_new: list[str] = []
    for arm in new_arms:
        if all((res_dir / arm / "crossplay" / f"eval_r{s}.json").exists() for s in SEEDS) and all(
            (res_dir / arm / "ood" / f"eval_r{s}.json").exists() for s in SEEDS
        ):
            present_new.append(arm)
            for s in SEEDS:
                d = json.loads(
                    (res_dir / arm / "crossplay" / f"eval_r{s}.json").read_text(encoding="utf-8")
                )
                cp[s][arm] = {int(g): v for g, v in d[arm].items()}
                d2 = json.loads(
                    (res_dir / arm / "ood" / f"eval_r{s}.json").read_text(encoding="utf-8")
                )
                ood[s][arm] = d2[arm]

    all_arms = [
        a
        for a in (
            "R0",
            "state_cov_yz250",
            "state_cov250",
            "two_mode",
            "varied250",
            "varied_hold",
            "varied250_obs_yield",
            "varied250_obs_yield_w2",
            "varied250_clamp",
        )
        if a in cp[0]
    ]

    summary: dict = {
        "arms": all_arms,
        "learned_cp": {},
        "learned_span": {},
        "ood": {},
        "ood_switch_span": {},
        "contrasts_vs_varied250": {},
        "contrasts_state_cov_yz": {},
    }

    for arm in all_arms:
        summary["learned_cp"][arm] = {}
        for cond in CONDS:
            cells = _cp_cells(cp, arm, cond, "all")
            summary["learned_cp"][arm][cond] = {
                m: dataclasses.asdict(cell_bootstrap_ci(cells_array(cells, m), n_boot=n_boot))
                for m in ("success", "cooperative", "forced_pull")
            }
        summary["learned_span"][arm] = {
            "all": dataclasses.asdict(
                handover_authority_span(
                    _cp_cells(cp, arm, "stay", "all"),
                    _cp_cells(cp, arm, "come", "all"),
                    n_boot=n_boot,
                )
            ),
            "cross": dataclasses.asdict(
                handover_authority_span(
                    _cp_cells(cp, arm, "stay", "cross"),
                    _cp_cells(cp, arm, "come", "cross"),
                    n_boot=n_boot,
                )
            ),
        }
        if arm in ood[0]:
            summary["ood"][arm] = {}
            for cond in OOD_CONDS:
                cells = [e[arm][cond] for e in ood]
                summary["ood"][arm][cond] = {
                    m: dataclasses.asdict(cell_bootstrap_ci(cells_array(cells, m), n_boot=n_boot))
                    for m in ("success", "cooperative", "forced_pull")
                }
            summary["ood_switch_span"][arm] = dataclasses.asdict(
                handover_authority_span(
                    [e[arm]["come_then_stay"] for e in ood],
                    [e[arm]["stay_then_come"] for e in ood],
                    n_boot=n_boot,
                )
            )

    # Key paired contrasts vs varied250 for P3 arms
    for arm in ("varied250_obs_yield", "varied250_obs_yield_w2", "varied250_clamp", "varied_hold"):
        if arm not in cp[0]:
            continue
        c_dict: dict = {}
        for cond in CONDS:
            c_dict[cond] = {}
            for m in ("success", "cooperative"):
                a_arr = cells_array(_cp_cells(cp, "varied250", cond, "all"), m)
                b_arr = cells_array(_cp_cells(cp, arm, cond, "all"), m)
                c_dict[cond][m] = dataclasses.asdict(
                    paired_cell_bootstrap_ci(a_arr, b_arr, n_boot=n_boot)
                )
        if arm in ood[0]:
            for cond in ("delay200", "come_then_stay", "stay_then_come"):
                c_dict[f"ood_{cond}"] = {}
                for m in ("success", "cooperative"):
                    a_arr = cells_array([e["varied250"][cond] for e in ood], m)
                    b_arr = cells_array([e[arm][cond] for e in ood], m)
                    c_dict[f"ood_{cond}"][m] = dataclasses.asdict(
                        paired_cell_bootstrap_ci(a_arr, b_arr, n_boot=n_boot)
                    )
        c_dict["learned_span"] = _span_diff(
            _cp_cells(cp, "varied250", "stay", "all"),
            _cp_cells(cp, "varied250", "come", "all"),
            _cp_cells(cp, arm, "stay", "all"),
            _cp_cells(cp, arm, "come", "all"),
            n_boot=n_boot,
        )
        summary["contrasts_vs_varied250"][arm] = c_dict

    # Key paired contrasts for state_cov_yz250
    if "state_cov_yz250" in cp[0]:
        summary["contrasts_state_cov_yz"] = {
            "state_cov_yz250_minus_R0_span": _span_diff(
                _cp_cells(cp, "R0", "stay", "all"),
                _cp_cells(cp, "R0", "come", "all"),
                _cp_cells(cp, "state_cov_yz250", "stay", "all"),
                _cp_cells(cp, "state_cov_yz250", "come", "all"),
                n_boot=n_boot,
            ),
            "varied250_minus_state_cov_yz250_span": _span_diff(
                _cp_cells(cp, "state_cov_yz250", "stay", "all"),
                _cp_cells(cp, "state_cov_yz250", "come", "all"),
                _cp_cells(cp, "varied250", "stay", "all"),
                _cp_cells(cp, "varied250", "come", "all"),
                n_boot=n_boot,
            ),
        }

    res_dir.mkdir(parents=True, exist_ok=True)
    (res_dir / "overnight_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    (res_dir / "overnight_report.md").write_text(_render_overnight_md(summary), encoding="utf-8")
    print(f"Wrote overnight report to {res_dir / 'overnight_report.md'}", flush=True)
    return summary


def _render_overnight_md(s: dict) -> str:
    lines = [
        "# Overnight Results: Clean State-Coverage Control (P2b) & Late-Giver Yielding (P3)",
        "",
        "All cells evaluated on identical paired seeds `3000..3099` across 3 training seeds "
        "(95% cell-stratified paired bootstrap CIs, 10,000 resamples).",
        "",
        "## 1. Learned Givers Cross-Play (3x3 = 900 eps/cell): Success / Strict Coop (%)",
        "",
        "| Arm | base | impatient_150 | late_150 | come | stay | Role-adapt span (pp) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for arm in s["arms"]:
        cols = []
        for c in CONDS:
            r = s["learned_cp"][arm][c]
            cols.append(f"{100 * r['success']['mean']:.1f} / {100 * r['cooperative']['mean']:.1f}")
        ra = _fmt_pp(_ci(s["learned_span"][arm]["all"]["role_adaptation_span"]), True)
        lines.append(f"| `{arm}` | " + " | ".join(cols) + f" | {ra} |")
    lines.append("")

    hdr2 = (
        "| Arm | late_150 strict coop | delay200 strict coop | come success "
        "| stay success | impatient_150 success | Role-adapt span |"
    )
    lines += [
        "## 2. Paired Contrasts vs `varied250` (Propuesta 3: Late Yielding, pp [95% CI])",
        "",
        hdr2,
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for arm, d in s["contrasts_vs_varied250"].items():
        l_c = _fmt_pp(_ci(d["late_150"]["cooperative"]), True)
        d_c = (
            _fmt_pp(_ci(d["ood_delay200"]["cooperative"]), True)
            if "ood_delay200" in d
            else "n/a"
        )
        cm = _fmt_pp(_ci(d["come"]["success"]), True)
        st = _fmt_pp(_ci(d["stay"]["success"]), True)
        im = _fmt_pp(_ci(d["impatient_150"]["success"]), True)
        ra = _fmt_pp(_ci(d["learned_span"]["role_adaptation_span_diff"]), True)
        lines.append(f"| `{arm}` | {l_c} | {d_c} | {cm} | {st} | {im} | {ra} |")
    lines.append("")

    ood_arms = [a for a in s["arms"] if a in s["ood"]]
    lines += [
        "## 3. OOD & Switch Probes (3 seeds x 100 = 300 eps/cond): Success / Strict Coop (%)",
        "",
        "| Condition | " + " | ".join(ood_arms) + " |",
        "|---" + "|---:" * len(ood_arms) + "|",
    ]
    for c in OOD_CONDS:
        vals = []
        for a in ood_arms:
            r = s["ood"][a][c]
            vals.append(f"{100 * r['success']['mean']:.1f} / {100 * r['cooperative']['mean']:.1f}")
        lines.append(f"| `{c}` | " + " | ".join(vals) + " |")
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "stage",
        choices=("state_cov_yz", "obs_yield", "clamp", "summary", "all"),
    )
    ap.add_argument("--rpl-root", type=Path, default=Path(__file__).resolve().parents[3])
    ap.add_argument("--run-root", type=Path, default=Path(__file__).resolve().parents[2] / "runs")
    ap.add_argument(
        "--res-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "results" / "overnight",
    )
    ap.add_argument("--n-eval", type=int, default=100)
    ap.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    seeds = tuple(args.seeds)

    if args.stage in ("state_cov_yz", "all"):
        run_state_cov_yz(
            args.rpl_root, args.run_root, args.res_dir, seeds, args.n_eval, args.device
        )
    if args.stage in ("obs_yield", "all"):
        run_obs_yield(args.rpl_root, args.res_dir, seeds, args.n_eval, args.device)
    if args.stage in ("clamp", "all"):
        run_clamp(args.rpl_root, args.run_root, args.res_dir, seeds, args.n_eval, args.device)
    if args.stage in ("summary", "all"):
        run_summary(args.rpl_root, args.res_dir)


if __name__ == "__main__":
    main()
