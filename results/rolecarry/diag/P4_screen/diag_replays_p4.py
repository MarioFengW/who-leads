"""Record & render 6 paired Phase-4 diagnostic MP4 replays + print frame-by-frame traces:
1a/1b. Zero-delay post_reverse (T4 i=2 seat=0): P3S_s73 detach vs P4MD_s83 yield+success
2a/2b. Scorecard v3 leader>follower (T4 i=7 seat=1): P3S_s72 success vs P4MD_s82 timeout
3a/3b. Demo orienting_leader (T1 i=2 seat=0): S2IB_s52 detach vs P4M_s80 follow+success
Plus numerical trace of P4MG_s84 post_reverse collision (T1 i=7 seat=1).
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
sys.path.insert(0, str(HERE.parent / "Z_demo_suite"))
sys.path.insert(0, str(HERE.parent / "V3_scorecard"))
import suite  # noqa: E402
import v3  # noqa: E402


def _run_one(job: dict) -> str:
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    import torch

    torch.set_num_threads(1)
    from who_leads.envs.tidycarry.params import Params
    from who_leads.envs.tidycarry.scene import test_scenes
    from who_leads.rolecarry.evaluation import RoleScenario, run_episode, scenario
    from who_leads.rolecarry.partners import EFFICIENT, LEADER, PASSIVE, TESTING

    p = Params()
    kind, task, i, seat = job["kind"], job["task"], job["i"], job["seat"]
    k = v3.TASKS.index(task)

    if kind in ("nodelay_rev", "orienting"):
        suite._init()
        if kind == "nodelay_rev":
            import who_leads.rolecarry.evaluation as ev

            base = ev.EvalRolePartner

            class ZeroDelay(base):
                def reset(self, routes, tracker, seat_) -> None:
                    super().reset(routes, tracker, seat_)
                    self.delay = 0
                    self.buf = [None]

            ev.EvalRolePartner = ZeroDelay
        scene = test_scenes(task, 64, key=1)[i]
        routes = suite._S["cache"].get(scene)
        forced = {
            j: (1.0 if routes.dec_cost[j][0] <= routes.dec_cost[j][1] else -1.0)
            for j in range(routes.n_decisions)
        }
        suite._MODE.clear()
        suite._MODE["row"] = "post_reverse" if kind == "nodelay_rev" else "orienting_leader"
        suite._REC.clear()
        subj = suite._subject(job["subj"], job["ckpt"])
        holder = suite._S["om"].HOLDER
        role = (
            RoleScenario(PASSIVE, EFFICIENT, None)
            if kind == "nodelay_rev"
            else RoleScenario(LEADER, TESTING, "strong")
        )
        t_key = lambda: suite._REC.get("t_rev")
        extra_kw = dict(forced_sides=forced)
    else:  # v3 leader>follower
        v3._init()
        scene = test_scenes(task, 16, key=1)[i]
        routes = v3._S["cache"].get(scene)
        f_sw = v3._stratified_sw1(1, 7, k, i)
        v3._CFG.clear()
        v3._CFG.update(mode="sw1", smooth=True, f1=f_sw)
        v3._REC.clear()
        subj = v3._subject(job["subj"], job["ckpt"])
        holder = v3._S["om"].HOLDER
        role = scenario("leader>follower")
        t_key = lambda: v3._REC.get("t_sw1")
        extra_kw = {}

    log = {"sv": [], "a": [], "pc": [], "rh": []}
    act0 = subj.act

    def wrap(view):
        a = np.clip(np.asarray(act0(view), float), -1, 1)
        log["sv"].append(view)
        log["a"].append(a)
        part = holder.get("partner")
        log["pc"].append(np.asarray(part.last_cmd, float).copy() if part is not None else np.zeros(3))
        r = subj.role()
        log["rh"].append(float(r[0]) if r is not None else float("nan"))
        return a

    subj.act = wrap
    out = run_episode(
        scene,
        routes,
        seat,
        subj,
        role=role,
        tier="train",
        rng_seed=7 + 1000 * k + i,
        leader_ctl="geo",
        record=job.get("render", True),
        **extra_kw,
    )
    goal = np.asarray(scene.goal, float)
    cols = {
        c: []
        for c in ("t", "bar", "dist", "edist", "speed", "a", "a_world", "p_cmd", "f_own", "f_partner", "f_own_xy", "bumped")
    }
    max_m = 0.0
    for n, (v, a) in enumerate(zip(log["sv"], log["a"], strict=True)):
        bar = np.asarray(v.bar_pos[:2], float)
        x = np.asarray(v.bar_mat[:2, 0], float)
        x /= max(float(np.hypot(*x)), 1e-9)
        y = np.array((-x[1], x[0]))
        cols["t"].append(n * p.decision_dt)
        cols["bar"].append(bar)
        cols["dist"].append(routes.value(bar, 0))
        cols["edist"].append(float(np.hypot(*(bar - goal))))
        cols["speed"].append(float(np.hypot(*v.bar_lin_vel[:2])))
        cols["a"].append(a)
        cols["a_world"].append(np.array((*(a[0] * x + a[1] * y), a[2])))
        cols["p_cmd"].append(log["pc"][n])
        cols["f_own"].append(float(np.linalg.norm(v.wrench[:3])))
        cols["f_partner"].append(np.nan)
        cols["f_own_xy"].append(np.asarray(v.wrench[:2], float))
        cols["bumped"].append(False)
        max_m = max(max_m, float(np.linalg.norm(v.wrench[3:6])))
    arr = {c: np.asarray(val) for c, val in cols.items()}
    t_ev = t_key()

    # Build concise frame-by-frame trace lines around event or end
    lines = [
        f"\n=== {job['stem']} ({job['subj']}, {kind} {task} i={i} s={seat}): "
        f"out={out['outcome']} t={out['time']:.2f}s maxF={np.max(arr['f_own']):.1f}N "
        f"meanF={np.mean(arr['f_own']):.1f}N meanV={np.mean(arr['speed']):.2f}m/s "
        f"d_end={arr['edist'][-1]:.2f}m maxM={max_m:.2f}Nm t_ev={t_ev} ==="
    ]
    n_tot = len(arr["t"])
    if job.get("trace_mode") == "event" and t_ev is not None:
        i0 = max(0, int(round(t_ev / p.decision_dt)) - 3)
        idxs = list(range(i0, min(n_tot, i0 + 30), 2))
    elif job.get("trace_mode") == "end":
        idxs = list(range(max(0, n_tot - 28), n_tot, 2))
    else:  # summary stride across post-switch
        i0 = int(round((t_ev or 0.0) / p.decision_dt))
        idxs = list(range(i0, n_tot, max(1, (n_tot - i0) // 12)))
    lines.append("    t   |bv|  |ws|  |wp|  cos   F3d  edist  rhat")
    for idx in idxs:
        ws = arr["a_world"][idx, :2]
        wp = arr["p_cmd"][idx, :2]
        nw, np_ = float(np.hypot(*ws)), float(np.hypot(*wp))
        cs = float(ws @ wp / max(nw * np_, 1e-6)) if nw > 1e-4 and np_ > 1e-4 else 0.0
        lines.append(
            f" {arr['t'][idx]:5.2f}  {arr['speed'][idx]:4.2f}  {nw:4.2f}  {np_:4.2f} "
            f"{cs:+5.2f} {arr['f_own'][idx]:5.1f}  {arr['edist'][idx]:5.2f}  {log['rh'][idx]:4.2f}"
        )

    if job.get("render", True):
        rp = out["replay"]
        every = max(1, int(round(p.decision_dt / rp["dt"])))
        rp["frames"] = rp["frames"][::every]
        meta = dict(
            subject=job["subj"],
            task=task,
            bank_index=i,
            start_skip=0.0,
            fam0=kind,
            kind=out["outcome"],
            time=len(arr["t"]) * p.decision_dt,
            seat=seat,
            t_ev=t_ev,
        )
        out_dir = HERE / "videos"
        out_dir.mkdir(parents=True, exist_ok=True)
        npz = out_dir / f"{job['stem']}.npz"
        np.savez_compressed(npz, meta=json.dumps(meta), **arr)
        (out_dir / f"{job['stem']}.replay.json").write_text(json.dumps(rp))
        subprocess.run(
            [sys.executable, str(REPO / "scripts/rolecarry/trace.py"), "render", str(npz), "--every", "3"],
            check=True,
        )
    return "\n".join(lines)


def main() -> None:
    jobs = [
        dict(stem="1a_nodelay_rev_P3S_s73_drop_T4_2_s0", kind="nodelay_rev", subj="P3S_s73", ckpt="results/rolecarry/checkpoints/P3S_s73/final.pt", task="T4", i=2, seat=0, trace_mode="event", render=True),
        dict(stem="1b_nodelay_rev_P4MD_s83_ok_T4_2_s0", kind="nodelay_rev", subj="P4MD_s83", ckpt="runs/rolecarry/P4MD_s83/final.pt", task="T4", i=2, seat=0, trace_mode="event", render=True),
        dict(stem="2a_l2f_P3S_s72_ok_T4_7_s1", kind="v3_l2f", subj="P3S_s72", ckpt="results/rolecarry/checkpoints/P3S_s72/final.pt", task="T4", i=7, seat=1, trace_mode="stride", render=True),
        dict(stem="2b_l2f_P4MD_s82_tout_T4_7_s1", kind="v3_l2f", subj="P4MD_s82", ckpt="runs/rolecarry/P4MD_s82/final.pt", task="T4", i=7, seat=1, trace_mode="stride", render=True),
        dict(stem="3a_orient_S2IB_s52_drop_T1_2_s0", kind="orienting", subj="S2IB_s52", ckpt="results/rolecarry/checkpoints/S2IB_s52/final.pt", task="T1", i=2, seat=0, trace_mode="end", render=True),
        dict(stem="3b_orient_P4M_s80_ok_T1_2_s0", kind="orienting", subj="P4M_s80", ckpt="runs/rolecarry/P4M_s80/final.pt", task="T1", i=2, seat=0, trace_mode="stride", render=True),
        dict(stem="4_nodelay_rev_P4MG_s84_col_T1_7_s1", kind="nodelay_rev", subj="P4MG_s84", ckpt="runs/rolecarry/P4MG_s84/final.pt", task="T1", i=7, seat=1, trace_mode="end", render=False),
    ]
    with ProcessPoolExecutor(7) as ex:
        out_txt = "\n".join(ex.map(_run_one, jobs))
    print(out_txt, flush=True)
    (HERE / "traces_p4.log").write_text(out_txt + "\n")


if __name__ == "__main__":
    main()
