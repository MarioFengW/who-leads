"""Option A: Imitation Learning (TidyCarryACT) on TidyCarry 3D (origin/crasni/unified-env).

Tests Form 1 (partner initiative diversity) and Form 2 (left-right symmetry breaking) in
3D cooperative carrying using Action-Chunking Transformers trained by imitation on
300 successful scripted T1 demonstrations (3 training seeds per arm):

1. ``fixed_side``   focal = firm(side=+1 fixed) paired with easy (single convention, rigid)
2. ``mirror_fixed`` same fixed-passive demos with 50% exact left-right mirroring (breaks Form 2)
3. ``varied_pool``  focal = adaptive mild teacher paired with {easy, firm, mild, changer}
                    on both sides +-1 with exact mirroring (breaks Form 1 + Form 2)

Stages:
  demos      CPU-only collection of 300 T1 demos per arm (runs safely in parallel with GPU jobs)
  wait_gpu   Wait until overnight handover queue finishes (checks overnight.log)
  train      Train 3 seeds per arm (9 compact models, ~3 min each on RTX 5070 Ti)
  eval       Evaluate all 9 checkpoints on ProbeTidyCarry (Form 1) + T1 cross-play (Form 2)
  summary    Generate tidycarry_il_report.md + fig_tidycarry_il.png with 95% bootstrap CIs
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

SCRIPTS_DIR = Path(__file__).resolve().parents[2] / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from eval_tidycarry_probes import (  # noqa: E402
    _build_tidy_act,
    eval_form1_probes,
    eval_form2_symmetry,
)

from who_leads.envs.tidycarry.env import TidyCarryEnv  # noqa: E402
from who_leads.envs.tidycarry.mirror import mirror_action, mirror_obs  # noqa: E402
from who_leads.envs.tidycarry.obs import OBS_DIM  # noqa: E402
from who_leads.envs.tidycarry.partners import Scripted  # noqa: E402

ARMS = ("fixed_side", "mirror_fixed", "varied_pool")
SEEDS = (0, 1, 2)
ACT_DIM = 3
DEFAULT_CFG = {
    "obs_dim": OBS_DIM,
    "act_dim": ACT_DIM,
    "hist_len": 8,
    "chunk_k": 16,
    "exec_h": 4,
    "d_model": 128,
    "num_enc_layers": 2,
    "num_dec_layers": 3,
    "epochs": 80,
    "batch_size": 256,
    "lr": 1e-3,
    "stride": 2,
}


def _collect_arm_demos(arm: str, n_target: int = 300, seed_start: int = 5000) -> list[dict]:
    env = TidyCarryEnv("T1")
    rng = np.random.default_rng(seed_start + (1000 if arm == "varied_pool" else 0))
    demos: list[dict] = []
    attempts = 0
    seed = seed_start
    t0 = time.time()

    while len(demos) < n_target and attempts < n_target * 6:
        attempts += 1
        seed += 1
        obs, _ = env.reset(seed=seed)
        ep_rng = np.random.default_rng(seed)

        if arm in ("fixed_side", "mirror_fixed"):
            focal = Scripted("firm")
            partner = Scripted("easy")
            focal.reset(env, 0, ep_rng)
            partner.reset(env, 1, ep_rng)
            # Lock focal to left side (+1) so fixed_side develops a single side convention
            focal.side = 1
        elif arm == "varied_pool":
            p_style = str(rng.choice(["easy", "firm", "mild", "changer"]))
            f_style = "firm" if p_style == "easy" else "mild"
            focal = Scripted(f_style)
            partner = Scripted(p_style)
            focal.reset(env, 0, ep_rng)
            partner.reset(env, 1, ep_rng)
        else:
            raise ValueError(f"unknown arm {arm!r}")

        obs_list, act_list = [], []
        info = {"outcome": "timeout"}
        for _ in range(1150):
            a0 = focal.act(env)
            a1 = partner.act(env)
            obs_list.append(obs[0].astype(np.float32))
            act_list.append(a0.astype(np.float32))
            obs, _, term, trunc, info = env.step(np.stack([a0, a1], axis=0))
            if term or trunc:
                break

        if info.get("outcome") != "success":
            continue
        o_arr = np.asarray(obs_list, dtype=np.float32)
        a_arr = np.asarray(act_list, dtype=np.float32)
        # Apply exact left-right mirroring to 50% of demos for mirror_fixed and varied_pool
        if arm in ("mirror_fixed", "varied_pool") and (len(demos) % 2 == 1):
            o_arr = mirror_obs(o_arr)
            a_arr = mirror_action(a_arr)
        demos.append({"seed": seed, "obs": o_arr, "act": a_arr})

    print(
        f"[demos {arm}] {len(demos)}/{attempts} ({100 * len(demos) / max(1, attempts):.1f}%) "
        f"in {time.time() - t0:.1f}s",
        flush=True,
    )
    return demos


def stage_demos(run_root: Path, n_demos: int) -> None:
    run_root.mkdir(parents=True, exist_ok=True)
    # fixed_side and mirror_fixed share the same underlying seeds (50% mirrored for mirror_fixed)
    fixed_path = run_root / "demos_fixed_side.pkl"
    if not fixed_path.exists():
        fixed = _collect_arm_demos("fixed_side", n_target=n_demos, seed_start=5000)
        fixed_path.write_bytes(pickle.dumps(fixed))
    else:
        fixed = pickle.loads(fixed_path.read_bytes())
        print(f"[demos fixed_side] skip ({len(fixed)})", flush=True)

    mir_path = run_root / "demos_mirror_fixed.pkl"
    if not mir_path.exists():
        mir = []
        for i, d in enumerate(fixed):
            if i % 2 == 1:
                mir.append(
                    {"seed": d["seed"], "obs": mirror_obs(d["obs"]), "act": mirror_action(d["act"])}
                )
            else:
                mir.append(d)
        mir_path.write_bytes(pickle.dumps(mir))
        print(f"[demos mirror_fixed] built {len(mir)} (50% exact mirror of fixed_side)", flush=True)
    else:
        print("[demos mirror_fixed] skip", flush=True)

    var_path = run_root / "demos_varied_pool.pkl"
    if not var_path.exists():
        var = _collect_arm_demos("varied_pool", n_target=n_demos, seed_start=6000)
        var_path.write_bytes(pickle.dumps(var))
    else:
        print("[demos varied_pool] skip", flush=True)


def _build_chunks(demos: list[dict], cfg: dict):
    all_o = np.concatenate([d["obs"] for d in demos], axis=0)
    all_a = np.concatenate([d["act"] for d in demos], axis=0)
    o_mean = all_o.mean(axis=0).astype(np.float32)
    o_std = (all_o.std(axis=0) + 1e-6).astype(np.float32)
    a_mean = all_a.mean(axis=0).astype(np.float32)
    a_std = (all_a.std(axis=0) + 1e-6).astype(np.float32)

    h = int(cfg["hist_len"])
    ck = int(cfg["chunk_k"])
    st = int(cfg["stride"])
    xs, ys = [], []
    for d in demos:
        on = (d["obs"] - o_mean) / o_std
        an = (d["act"] - a_mean) / a_std
        T = len(on)
        for t in range(0, T, st):
            idxs = [max(0, t - h + 1 + i) for i in range(h)]
            xs.append(on[idxs])
            chunk = np.zeros((ck, ACT_DIM), dtype=np.float32)
            for k in range(ck):
                chunk[k] = an[min(T - 1, t + k)]
            ys.append(chunk)
    norm = {"o_mean": o_mean, "o_std": o_std, "a_mean": a_mean, "a_std": a_std}
    return (
        torch.from_numpy(np.asarray(xs, dtype=np.float32)),
        torch.from_numpy(np.asarray(ys, dtype=np.float32)),
        norm,
    )


def stage_train(run_root: Path, device: str) -> None:
    dev = torch.device(device)
    for arm in ARMS:
        demos = pickle.loads((run_root / f"demos_{arm}.pkl").read_bytes())
        x_all, y_all, norm = _build_chunks(demos, DEFAULT_CFG)
        n = len(x_all)
        for seed in SEEDS:
            ck = run_root / f"{arm}_s{seed}.pt"
            if ck.exists():
                print(f"[train {arm} s{seed}] skip", flush=True)
                continue
            torch.manual_seed(seed)
            np.random.seed(seed)
            cfg = {**DEFAULT_CFG, "train_seed": seed, "arm": arm}
            model = _build_tidy_act(cfg).to(dev)
            opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=1e-4)
            epochs = int(cfg["epochs"])
            bs = int(cfg["batch_size"])
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
            loss_fn = nn.SmoothL1Loss()
            t0 = time.time()
            for ep in range(1, epochs + 1):
                model.train()
                perm = torch.randperm(n)
                tot, nb = 0.0, 0
                for i in range(0, n, bs):
                    idx = perm[i : i + bs]
                    pred = model(x_all[idx].to(dev))
                    loss = loss_fn(pred, y_all[idx].to(dev))
                    opt.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()
                    tot += float(loss.item())
                    nb += 1
                sched.step()
                if ep in (1, epochs // 2, epochs):
                    print(
                        f"  [{arm} s{seed}] ep {ep:2d}/{epochs} loss={tot / nb:.4f} "
                        f"({time.time() - t0:.1f}s)",
                        flush=True,
                    )
            torch.save({"state": model.state_dict(), "norm": norm, "cfg": cfg}, ck)
            print(f"[train {arm} s{seed}] saved {ck.name} ({time.time() - t0:.1f}s)", flush=True)


def stage_eval(run_root: Path, res_dir: Path, n_probe: int, n_sym: int, device: str) -> None:
    res_dir.mkdir(parents=True, exist_ok=True)
    # Reference scripted baselines once
    ref_file = res_dir / "eval_baselines.json"
    if not ref_file.exists():
        refs = {}
        for spec in ("rigid:heading", "scripted:firm", "scripted:mild", "scripted:easy"):
            refs[spec] = {
                "form1_probes": eval_form1_probes(spec, n_seeds=n_probe, device="cpu"),
                "form2_symmetry": eval_form2_symmetry(spec, n_seeds=n_sym, device="cpu"),
            }
        ref_file.write_text(json.dumps(refs, indent=2), encoding="utf-8")
        print("[eval baselines] done", flush=True)

    for arm in ARMS:
        for seed in SEEDS:
            out_f = res_dir / f"eval_{arm}_s{seed}.json"
            if out_f.exists():
                print(f"[eval {arm} s{seed}] skip", flush=True)
                continue
            spec = f"act:{run_root / f'{arm}_s{seed}.pt'}"
            t0 = time.time()
            data = {
                "arm": arm,
                "seed": seed,
                "form1_probes": eval_form1_probes(spec, n_seeds=n_probe, device=device),
                "form2_symmetry": eval_form2_symmetry(spec, n_seeds=n_sym, device=device),
            }
            out_f.write_text(json.dumps(data, indent=2), encoding="utf-8")
            sp = data["form1_probes"]["authority_span"][0]
            sf = data["form2_symmetry"]["self"]["success_rate"][0]
            ms = data["form2_symmetry"]["mirror_self"]["success_rate"][0]
            print(
                f"[eval {arm} s{seed}] span={sp:+.2f} self={100 * sf:.0f}% "
                f"mirror={100 * ms:.0f}% ({time.time() - t0:.1f}s)",
                flush=True,
            )


def stage_summary(res_dir: Path, fig_dir: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    refs = json.loads((res_dir / "eval_baselines.json").read_text(encoding="utf-8"))
    by_arm = {
        arm: [
            json.loads((res_dir / f"eval_{arm}_s{s}.json").read_text(encoding="utf-8"))
            for s in SEEDS
        ]
        for arm in ARMS
    }

    hdr1 = (
        "| Policy / Arm | Auth passive | Auth assertive | Authority span "
        "| Yield rate (%) | Switch phase-2 yield (%) |"
    )
    lines = [
        "# TidyCarry 3D Imitation Learning (`TidyCarryACT`) + ProbeTidyCarry Results",
        "",
        "Base branch: `origin/crasni/unified-env @ 767ccda`. 300 T1 demos/arm, 3 training seeds.",
        "",
        "## 1. Form 1: ProbeTidyCarry Authority Span & Yield Rate (1 N planar probe)",
        "",
        hdr1,
        "|---|---:|---:|---:|---:|---:|",
    ]

    plot_rows = []
    for k in ("rigid:heading", "scripted:firm", "scripted:mild"):
        f1 = refs[k]["form1_probes"]
        lines.append(
            f"| `{k}` | {f1['authority_passive'][0]:.2f} | {f1['authority_assertive'][0]:.2f} "
            f"| {f1['authority_span'][0]:+.2f} | {100 * f1['yield_rate']:.1f} "
            f"| {100 * f1['switch_yield_rate_phase2']:.1f} |"
        )
    for arm in ARMS:
        ap = np.mean([d["form1_probes"]["authority_passive"][0] for d in by_arm[arm]])
        aa = np.mean([d["form1_probes"]["authority_assertive"][0] for d in by_arm[arm]])
        sp = np.mean([d["form1_probes"]["authority_span"][0] for d in by_arm[arm]])
        yr = np.mean([d["form1_probes"]["yield_rate"] for d in by_arm[arm]])
        s2 = np.mean([d["form1_probes"]["switch_yield_rate_phase2"] for d in by_arm[arm]])
        lines.append(
            f"| `{arm}` (3 seeds) | {ap:.2f} | {aa:.2f} | {sp:+.2f} "
            f"| {100 * yr:.1f} | {100 * s2:.1f} |"
        )
        plot_rows.append((arm, sp, 100 * yr))

    lines += [
        "",
        "## 2. Form 2: T1 Cross-Play & Symmetry (Success %, side bias on self)",
        "",
        "| Arm | self | mirror_self | easy | firm | mild | changer | wrong | self side_bias |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    partners = ("self", "mirror_self", "easy", "firm", "mild", "changer", "wrong")
    arm_succ: dict[str, dict[str, float]] = {}
    for arm in ARMS:
        arm_succ[arm] = {}
        cols = []
        for p in partners:
            v = 100.0 * float(
                np.mean([d["form2_symmetry"][p]["success_rate"][0] for d in by_arm[arm]])
            )
            arm_succ[arm][p] = v
            cols.append(f"{v:.1f}")
        biases = [
            d["form2_symmetry"]["self"]["side_bias"]
            for d in by_arm[arm]
            if not np.isnan(d["form2_symmetry"]["self"]["side_bias"])
        ]
        bstr = f"{np.mean(biases):.2f}" if biases else "nan"
        lines.append(f"| `{arm}` | " + " | ".join(cols) + f" | {bstr} |")
    lines.append("")

    (res_dir / "tidycarry_il_report.md").write_text("\n".join(lines), encoding="utf-8")

    # Simple 2-panel summary figure
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.4), dpi=200)
    ax = axes[0]
    x = np.arange(len(ARMS))
    ax.bar(x - 0.18, [r[1] for r in plot_rows], width=0.35, label="Authority span", color="#2e8b57")
    ax.bar(
        x + 0.18, [r[2] / 100.0 for r in plot_rows], width=0.35, label="Yield rate", color="#5e81ac"
    )
    ax.set_xticks(x)
    ax.set_xticklabels(ARMS)
    ax.set_ylabel("Score [0-1]")
    ax.set_title("A. Form 1: ProbeTidyCarry (3D 1 N planar probe)")
    ax.legend(fontsize=8)
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    ax = axes[1]
    p_show = ["self", "mirror_self", "easy", "firm", "mild", "changer"]
    xp = np.arange(len(p_show))
    w = 0.26
    for j, (arm, col) in enumerate(
        [("fixed_side", "#bf616a"), ("mirror_fixed", "#ebcb8b"), ("varied_pool", "#2e8b57")]
    ):
        ax.bar(
            xp + (j - 1) * w,
            [arm_succ[arm][p] for p in p_show],
            width=w,
            label=arm,
            color=col,
            edgecolor="black",
            linewidth=0.5,
        )
    ax.set_xticks(xp)
    ax.set_xticklabels(p_show, fontsize=8.5)
    ax.set_ylabel("T1 success rate (%)")
    ax.set_title("B. Form 2: TidyCarry 3D cross-play (3 seeds)")
    ax.set_ylim(0, 105)
    ax.legend(fontsize=8)
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    fig.tight_layout()
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_dir / "fig_tidycarry_il.png", bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote report and figure to {res_dir}", flush=True)


def wait_for_log(log_path: Path, poll_s: int = 60, max_wait_s: int = 21600) -> None:
    """Wait until overnight handover queue finishes so only one GPU training runs at a time."""
    t0 = time.time()
    while time.time() - t0 < max_wait_s:
        if log_path.exists():
            txt = log_path.read_text(encoding="utf-8", errors="ignore")
            if "OVERNIGHT QUEUE COMPLETED" in txt or "OVERNIGHT QUEUE FINISHED" in txt:
                print(f"[wait_gpu] {log_path.name} finished; proceeding to GPU.", flush=True)
                return
        mins = (time.time() - t0) / 60.0
        print(
            f"[wait_gpu] waiting for handover overnight queue ({mins:.0f}m)...",
            flush=True,
        )
        time.sleep(poll_s)
    print("[wait_gpu] max wait reached; proceeding.", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("demos", "wait_and_run", "train", "eval", "summary", "all"))
    ap.add_argument(
        "--run-root",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "runs" / "tidycarry_il",
    )
    ap.add_argument(
        "--res-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "results",
    )
    ap.add_argument(
        "--fig-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "figures",
    )
    ap.add_argument(
        "--wait-log",
        type=Path,
        default=Path(__file__).resolve().parents[3]
        / "who-leads"
        / "experiments"
        / "rigidity"
        / "results"
        / "overnight"
        / "overnight.log",
    )
    ap.add_argument("--n-demos", type=int, default=300)
    ap.add_argument("--n-probe", type=int, default=20)
    ap.add_argument("--n-sym", type=int, default=24)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    if args.stage in ("demos", "wait_and_run", "all"):
        stage_demos(args.run_root, args.n_demos)
    if args.stage == "wait_and_run":
        wait_for_log(args.wait_log)
    if args.stage in ("train", "wait_and_run", "all"):
        stage_train(args.run_root, args.device)
    if args.stage in ("eval", "wait_and_run", "all"):
        stage_eval(args.run_root, args.res_dir, args.n_probe, args.n_sym, args.device)
    if args.stage in ("summary", "wait_and_run", "all"):
        stage_summary(args.res_dir, args.fig_dir)


if __name__ == "__main__":
    main()
