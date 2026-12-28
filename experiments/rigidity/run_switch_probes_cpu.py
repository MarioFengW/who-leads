"""Part B: CPU-only acting-order & counterfactual SwitchGiver yield-latency probe.

Runs strictly on CPU (CUDA disabled, single process, 2 torch threads) so it does not touch
any GPU workload. Evaluates paired non-switch vs mid-episode switch episodes on identical
seeds to measure:
1. Acting order (``first_actor``, ``receiver_close_cmd_step``, ``giver_open_cmd_step``).
2. Causal counterfactual response latency after ``SwitchGiver`` changes mode 40 steps after
   the lift:
   - ``in_come`` vs ``come_then_stay`` (sign +1: takeover response when partner stops coming)
   - ``in_stay`` vs ``stay_then_come`` (sign -1: yield response when partner starts coming)

Invoke with ``final-project/.venv/Scripts/python.exe`` and
``PYTHONPATH=<final-project-sensing/src>;<who-leads/src>`` and ``CUDA_VISIBLE_DEVICES=-1``.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

# Enforce strict CPU isolation before importing torch.
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np  # noqa: E402
import torch  # noqa: E402
from bimanual_chunk.coplay import load_learned_arm  # noqa: E402
from bimanual_chunk.coplay.metrics import (  # noqa: E402
    acting_order,
    handover_kind,
    handover_kind_strict,
)
from bimanual_chunk.coplay.ood import make_ood_giver  # noqa: E402
from bimanual_chunk.coplay.stubborn import _is_lifted  # noqa: E402
from bimanual_chunk.env import (  # noqa: E402
    BAR,
    ClosedLoopReceiver,
    HandoverEEEnv,
    ReceiverProfile,
)
from bimanual_chunk.eval.outcomes import classify_outcome  # noqa: E402

from who_leads.metrics.handover import (  # noqa: E402
    cell_bootstrap_ci,
    counterfactual_response_latency,
    paired_cell_bootstrap_ci,
)

SEEDS = (0, 1, 2)
ARMS = ("R0", "two_mode", "varied250", "blind")
CONDS = ("in_come", "come_then_stay", "in_stay", "stay_then_come")
WIDE = {"meet_x_center": -0.06, "meet_x_halfwidth": 0.20}
MAX_STEPS = 900
SUSTAINED_HOLD = 25
EXEC_H = 10
DELTA_THRESHOLD_M = 0.015  # 1.5 cm sustained receiver EE divergence along switch axis
HOLD_STEPS = 5
WINDOW_STEPS = 200
TRACE_POST_STEPS = 200  # store receiver x trajectory [switch_step - 20 : switch_step + 200]


def _receiver_ckpt(rpl_root: Path, arm: str, seed: int) -> Path:
    suffix = "" if seed == 0 else f"_s{seed}"
    if arm == "R0":
        return rpl_root / "final-project" / "runs" / f"round0_bar_s{seed}" / "receiver.pt"
    if arm == "two_mode":
        base = rpl_root / "final-project-come-stay" / "runs" / "come_stay"
        return base / f"two_mode{suffix}" / "receiver.pt"
    if arm == "varied250":
        base = rpl_root / "final-project-sensing" / "runs" / "come_stay"
        return base / f"varied250{suffix}" / "receiver.pt"
    if arm == "blind":
        base = rpl_root / "final-project-sensing" / "runs" / "come_stay"
        return base / f"blind{suffix}" / "receiver.pt"
    raise ValueError(f"unknown arm {arm!r}")


def rollout_with_trace(env: HandoverEEEnv, giver, receiver, seed: int) -> dict:
    obs = env.reset(seed=seed)
    giver.reset()
    receiver.reset()
    g_cmd: list[float] = []
    r_cmd: list[float] = []
    lifted: list[bool] = []
    rec_x: list[float] = []
    giv_x: list[float] = []
    obj_x: list[float] = []
    lift_step: int | None = None
    info = {"sustained_success": False, "premature_release": False, "shared_contact_steps": 0}

    for _ in range(env.max_steps):
        if lift_step is None and _is_lifted(obs):
            lift_step = int(obs["step"])
        rec_x.append(float(obs["left_ee_pos"][0]))
        giv_x.append(float(obs["right_ee_pos"][0]))
        obj_x.append(float(obs["handover_xyz"][0]))
        al = receiver(obs)
        ar = giver(obs)
        obs, info = env.step(al, ar)
        g_cmd.append(float(ar[7]))
        r_cmd.append(float(al[7]))
        lifted.append(bool(info["ever_lifted_by_giver"]))
        if info["sustained_success"]:
            break

    order = acting_order(np.asarray(g_cmd), np.asarray(r_cmd), np.asarray(lifted))
    success = bool(info["sustained_success"])
    lost = bool(info["premature_release"])
    return {
        "seed": seed,
        "success": success,
        "lost": lost,
        "outcome": classify_outcome(success, lost, int(info["shared_contact_steps"])),
        "steps": env.step_count,
        "lift_step": lift_step,
        "switch_step": getattr(giver, "switch_step", None),
        **order,
        "handover": handover_kind(success, order["giver_open_cmd_step"]),
        "handover_strict": handover_kind_strict(success, getattr(env, "giver_release_open", None)),
        "rec_x": rec_x,
        "giv_x": giv_x,
        "obj_x": obj_x,
    }


def _extract_pair_metrics(base_ep: dict, switch_ep: dict, sign_dir: float) -> dict:
    sw = switch_ep["switch_step"]
    if sw is None:
        return {
            "seed": base_ep["seed"],
            "switch_step": None,
            "latency": None,
            "responded": False,
            "pre_switch_max_diff": None,
            "delta_trace": None,
        }
    lat, pre_max = counterfactual_response_latency(
        base_ep["rec_x"],
        switch_ep["rec_x"],
        switch_step=int(sw),
        sign_dir=sign_dir,
        threshold=DELTA_THRESHOLD_M,
        hold_steps=HOLD_STEPS,
        window_steps=WINDOW_STEPS,
    )
    # Aligned post-switch signed delta trace (padded with NaN if episode ended early)
    n = min(len(base_ep["rec_x"]), len(switch_ep["rec_x"]))
    trace = np.full(TRACE_POST_STEPS, np.nan, dtype=float)
    avail = max(0, min(TRACE_POST_STEPS, n - int(sw)))
    if avail > 0:
        x0 = np.asarray(base_ep["rec_x"][int(sw) : int(sw) + avail], dtype=float)
        x1 = np.asarray(switch_ep["rec_x"][int(sw) : int(sw) + avail], dtype=float)
        trace[:avail] = np.sign(sign_dir) * (x1 - x0)
    return {
        "seed": base_ep["seed"],
        "switch_step": int(sw),
        "latency": lat,
        "responded": lat is not None,
        "pre_switch_max_diff": pre_max,
        "delta_trace": [None if np.isnan(v) else round(float(v), 5) for v in trace],
    }


def _strip_traces(ep: dict) -> dict:
    return {k: v for k, v in ep.items() if k not in ("rec_x", "giv_x", "obj_x")}


def eval_arm_seed(
    rpl_root: Path, arm: str, seed: int, eval_seeds: list[int], out_file: Path
) -> dict:
    if out_file.exists():
        print(f"[skip] {out_file.name} already exists", flush=True)
        return json.loads(out_file.read_text(encoding="utf-8"))

    env = HandoverEEEnv(max_steps=MAX_STEPS, sustained_hold_steps=SUSTAINED_HOLD, obj=BAR)
    if arm == "oracle":
        receiver = ClosedLoopReceiver(ReceiverProfile("oracle", **WIDE), obj=BAR)
    else:
        ckpt = _receiver_ckpt(rpl_root, arm, seed)
        receiver = load_learned_arm(ckpt, "receiver", EXEC_H, device="cpu")

    t0 = time.time()
    raw_by_cond: dict[str, list[dict]] = {}
    for cond in CONDS:
        raw_by_cond[cond] = [
            rollout_with_trace(env, make_ood_giver(cond), receiver, s) for s in eval_seeds
        ]

    takeover_pairs = [
        _extract_pair_metrics(b, sw, sign_dir=+1.0)
        for b, sw in zip(raw_by_cond["in_come"], raw_by_cond["come_then_stay"], strict=True)
    ]
    yield_pairs = [
        _extract_pair_metrics(b, sw, sign_dir=-1.0)
        for b, sw in zip(raw_by_cond["in_stay"], raw_by_cond["stay_then_come"], strict=True)
    ]

    payload = {
        "arm": arm,
        "train_seed": seed,
        "n_eval": len(eval_seeds),
        "eval_seed_start": eval_seeds[0],
        "episodes": {c: [_strip_traces(e) for e in rows] for c, rows in raw_by_cond.items()},
        "pairs": {
            "takeover_come_to_stay": takeover_pairs,
            "yield_stay_to_come": yield_pairs,
        },
    }
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(payload), encoding="utf-8")

    tk_rate = 100.0 * np.mean([p["responded"] for p in takeover_pairs])
    yd_rate = 100.0 * np.mean([p["responded"] for p in yield_pairs])
    pre_max = max(
        [p["pre_switch_max_diff"] or 0.0 for p in takeover_pairs + yield_pairs] or [0.0]
    )
    print(
        f"[{arm} s{seed}] takeover_resp={tk_rate:.1f}% yield_resp={yd_rate:.1f}% "
        f"pre_max={pre_max:.2e} ({time.time() - t0:.1f}s)",
        flush=True,
    )
    return payload


def summarize(probe_dir: Path, arms: tuple[str, ...], n_boot: int = 10_000) -> dict:
    all_arms = ("oracle", *arms)
    summary: dict = {"arms": {}, "contrasts": {}}

    arm_cells: dict[str, dict[str, np.ndarray]] = {}
    for arm in all_arms:
        seeds = (0,) if arm == "oracle" else SEEDS
        datas = [
            json.loads((probe_dir / f"{arm}_s{s}.json").read_text(encoding="utf-8")) for s in seeds
        ]
        arm_cells[arm] = {}
        arm_info: dict = {"n_cells": len(datas), "n_eval_per_cell": datas[0]["n_eval"]}

        for pair_key in ("takeover_come_to_stay", "yield_stay_to_come"):
            resp_2d = np.asarray(
                [[float(p["responded"]) for p in d["pairs"][pair_key]] for d in datas], dtype=float
            )
            arm_cells[arm][pair_key] = resp_2d
            lats = [
                int(p["latency"])
                for d in datas
                for p in d["pairs"][pair_key]
                if p["latency"] is not None
            ]
            pre_max = max(
                [
                    float(p["pre_switch_max_diff"])
                    for d in datas
                    for p in d["pairs"][pair_key]
                    if p["pre_switch_max_diff"] is not None
                ]
                or [0.0]
            )
            traces = [
                [np.nan if v is None else float(v) for v in p["delta_trace"]]
                for d in datas
                for p in d["pairs"][pair_key]
                if p["delta_trace"] is not None
            ]
            mean_trace = (
                np.nanmean(np.asarray(traces, dtype=float), axis=0).tolist() if traces else []
            )
            ci = cell_bootstrap_ci(resp_2d, n_boot=n_boot)
            arm_info[pair_key] = {
                "response_rate": {"mean": ci.mean, "lo": ci.lo, "hi": ci.hi},
                "n_responded": len(lats),
                "n_total": int(resp_2d.size),
                "median_latency_steps": float(np.median(lats)) if lats else None,
                "iqr_latency_steps": (
                    [float(np.quantile(lats, 0.25)), float(np.quantile(lats, 0.75))]
                    if lats
                    else None
                ),
                "pre_switch_max_diff": pre_max,
                "mean_delta_trace": [
                    None if np.isnan(v) else round(v, 5) for v in mean_trace
                ],
            }

        # Acting order summary per condition
        arm_info["acting_order"] = {}
        for cond in CONDS:
            eps = [e for d in datas for e in d["episodes"][cond]]
            n = len(eps)
            rec_first = sum(e["first_actor"] == "receiver" for e in eps) / n
            giv_first = sum(e["first_actor"] == "giver" for e in eps) / n
            gaps = [
                int(e["giver_open_cmd_step"]) - int(e["receiver_close_cmd_step"])
                for e in eps
                if e["giver_open_cmd_step"] is not None and e["receiver_close_cmd_step"] is not None
            ]
            succ = sum(e["success"] for e in eps) / n
            coop = sum(e["success"] and e["handover_strict"] == "cooperative" for e in eps) / n
            forced = sum(e["success"] and e["handover_strict"] == "forced_pull" for e in eps) / n
            arm_info["acting_order"][cond] = {
                "n": n,
                "success": succ,
                "cooperative": coop,
                "forced_pull": forced,
                "receiver_first": rec_first,
                "giver_first": giv_first,
                "median_open_minus_close": float(np.median(gaps)) if gaps else None,
            }
        summary["arms"][arm] = arm_info

    for a, b in (("R0", "varied250"), ("two_mode", "varied250"), ("varied250", "blind")):
        if a in arm_cells and b in arm_cells:
            summary["contrasts"][f"{b}_minus_{a}"] = {}
            for pair_key in ("takeover_come_to_stay", "yield_stay_to_come"):
                ci = paired_cell_bootstrap_ci(
                    arm_cells[a][pair_key], arm_cells[b][pair_key], n_boot=n_boot
                )
                summary["contrasts"][f"{b}_minus_{a}"][pair_key] = {
                    "mean": ci.mean,
                    "lo": ci.lo,
                    "hi": ci.hi,
                }

    (probe_dir / "switch_probes_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    (probe_dir / "switch_probes_report.md").write_text(
        _render_probe_md(summary), encoding="utf-8"
    )
    return summary


def _fmt_ci(d: dict, signed: bool = False) -> str:
    s = "+" if signed else ""
    return f"{100 * d['mean']:{s}.1f} [{100 * d['lo']:{s}.1f}, {100 * d['hi']:{s}.1f}]"


def _render_probe_md(summary: dict) -> str:
    hdr1 = (
        "| Arm | Takeover (`come->stay`) resp % [95% CI] | Takeover median latency (IQR) "
        "| Yield (`stay->come`) resp % [95% CI] | Yield median latency (IQR) "
        "| Max pre-switch diff (m) |"
    )
    hdr2 = (
        "| Arm | Condition | Success (%) | Strict coop (%) | Forced pull (%) "
        "| Receiver first (%) | Median giver_open - rec_close (steps) |"
    )
    lines = [
        "# Counterfactual Mid-Episode Switch Probes & Acting Order (CPU-only)",
        "",
        f"Paired non-switch vs switch trials on identical seeds (`threshold = "
        f"{DELTA_THRESHOLD_M * 100:.1f} cm`, `hold = {HOLD_STEPS}` steps, `window = "
        f"{WINDOW_STEPS}` steps after `switch_step = lift + 40`).",
        "",
        "## 1. Causal Switch Response Rate & Latency",
        "",
        hdr1,
        "|---|---:|---:|---:|---:|---:|",
    ]
    for arm, info in summary["arms"].items():
        tk = info["takeover_come_to_stay"]
        yd = info["yield_stay_to_come"]
        if tk["median_latency_steps"] is not None:
            q0, q1 = tk["iqr_latency_steps"]
            tk_lat = f"{tk['median_latency_steps']:.0f} ({q0:.0f}-{q1:.0f})"
        else:
            tk_lat = "none"
        if yd["median_latency_steps"] is not None:
            q0, q1 = yd["iqr_latency_steps"]
            yd_lat = f"{yd['median_latency_steps']:.0f} ({q0:.0f}-{q1:.0f})"
        else:
            yd_lat = "none"
        pmax = max(tk["pre_switch_max_diff"], yd["pre_switch_max_diff"])
        lines.append(
            f"| `{arm}` | {_fmt_ci(tk['response_rate'])} | {tk_lat} "
            f"| {_fmt_ci(yd['response_rate'])} | {yd_lat} | {pmax:.2e} |"
        )
    lines.append("")
    lines.append("Paired response-rate contrasts (pp [95% CI]):")
    for k, d in summary["contrasts"].items():
        lines.append(
            f"- `{k}`: takeover {_fmt_ci(d['takeover_come_to_stay'], signed=True)}, "
            f"yield {_fmt_ci(d['yield_stay_to_come'], signed=True)}"
        )
    lines.append("")
    lines.append("## 2. Acting Order & Strict Outcomes (CPU-only rollouts)")
    lines.append("")
    lines.append(hdr2)
    lines.append("|---|---|---:|---:|---:|---:|---:|")
    for arm, info in summary["arms"].items():
        for cond in CONDS:
            a = info["acting_order"][cond]
            med = a["median_open_minus_close"]
            gap = f"{med:.0f}" if med is not None else "n/a"
            lines.append(
                f"| `{arm}` | `{cond}` | {100 * a['success']:.1f} "
                f"| {100 * a['cooperative']:.1f} | {100 * a['forced_pull']:.1f} "
                f"| {100 * a['receiver_first']:.1f} | {gap} |"
            )
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rpl-root", type=Path, default=Path(__file__).resolve().parents[3])
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "results" / "switch_probes",
    )
    ap.add_argument("--n-eval", type=int, default=50)
    ap.add_argument("--seed-start", type=int, default=3000)
    ap.add_argument("--threads", type=int, default=2)
    args = ap.parse_args()

    assert not torch.cuda.is_available(), "CUDA must remain disabled so AIIM GPU run is untouched"
    torch.set_num_threads(args.threads)
    eval_seeds = list(range(args.seed_start, args.seed_start + args.n_eval))

    eval_arm_seed(args.rpl_root, "oracle", 0, eval_seeds, args.out_dir / "oracle_s0.json")
    for arm in ARMS:
        for seed in SEEDS:
            eval_arm_seed(
                args.rpl_root, arm, seed, eval_seeds, args.out_dir / f"{arm}_s{seed}.json"
            )
    summarize(args.out_dir, ARMS)
    print(f"Wrote switch probe summary to {args.out_dir / 'switch_probes_report.md'}", flush=True)


if __name__ == "__main__":
    main()
