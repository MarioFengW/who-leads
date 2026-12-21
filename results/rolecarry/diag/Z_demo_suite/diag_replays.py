"""Record & render 4 key Phase-2 diagnostic replays of S2IB_s52 in parallel on a ws host:
1. post_reverse detach (<1s) vs 2. post_reverse yield+success
3. orienting_leader detach vs 4. orienting_leader success
Also prints exact force / torque / yaw-windup diagnostics at detach.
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
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "V3_scorecard"))
import suite  # noqa: E402
import v3  # noqa: E402


def _rec_and_render(job: dict) -> str:
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    import torch

    torch.set_num_threads(1)
    suite._init()
    from who_leads.envs.tidycarry.params import Params
    from who_leads.envs.tidycarry.scene import test_scenes
    from who_leads.rolecarry.evaluation import RoleScenario, run_episode
    from who_leads.rolecarry.partners import EFFICIENT, LEADER, PASSIVE, TESTING

    p = Params()
    row, task, i, seat = job["row"], job["task"], job["i"], job["seat"]
    k = v3.TASKS.index(task)
    picked = v3._pick_decision_scenes(1, 16, 64)
    match = [x for x in picked if x[1] == task and x[2] == i][0]
    forced = {int(jk): val for jk, val in match[4].items()}
    scene = test_scenes(task, 64, key=1)[i]
    routes = suite._S["cache"].get(scene)
    suite._MODE.clear()
    suite._MODE["row"] = row
    suite._REC.clear()

    subj = suite._subject("S2IB_s52", "runs/rolecarry/S2IB_s52/final.pt")
    log = {"sv": [], "a": [], "pc": []}
    act0 = subj.act

    def wrap(view):
        a = np.clip(np.asarray(act0(view), float), -1, 1)
        log["sv"].append(view)
        log["a"].append(a)
        part = suite._S["om"].HOLDER.get("partner")
        log["pc"].append(np.asarray(part.last_cmd, float).copy() if part is not None else np.zeros(3))
        return a

    subj.act = wrap
    role = RoleScenario(PASSIVE, EFFICIENT, None) if row == "post_reverse" else RoleScenario(LEADER, TESTING, "strong")
    out = run_episode(
        scene,
        routes,
        seat,
        subj,
        role=role,
        tier="train",
        rng_seed=7 + 1000 * k + i,
        forced_sides=forced,
        leader_ctl="geo",
        record=True,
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
    rp = out["replay"]
    every = max(1, int(round(p.decision_dt / rp["dt"])))
    rp["frames"] = rp["frames"][::every]
    meta = dict(
        subject="S2IB_s52",
        task=task,
        bank_index=i,
        start_skip=0.0,
        fam0=row,
        kind=out["outcome"],
        time=len(arr["t"]) * p.decision_dt,
        seat=seat,
        t_rev=suite._REC.get("t_rev"),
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
    return (
        f"{job['stem']}: out={out['outcome']} t={out['time']:.1f}s "
        f"maxF={np.max(arr['f_own']):.1f}N maxM={max_m:.2f}Nm t_rev={suite._REC.get('t_rev')}"
    )


def main() -> None:
    eps = [json.loads(l) for l in open(HERE / "part2.jsonl") if json.loads(l)["name"] == "S2IB_s52"]
    def pick(row, pred):
        for e in eps:
            if e["row"] == row and pred(e):
                return e
        return None
    pr_det = pick("post_reverse", lambda e: e.get("drop1s_rev"))
    pr_ok = pick("post_reverse", lambda e: e["success"] and e.get("t_rev") is not None)
    or_det = pick("orienting_leader", lambda e: e["outcome"] == "detach")
    or_ok = pick("orienting_leader", lambda e: e["success"] and all(e["sides"][int(j)] == v for j, v in e["forced"].items()))
    jobs = [
        dict(stem="1_post_reverse_S2IB_s52_drop", row="post_reverse", task=pr_det["task"], i=pr_det["i"], seat=pr_det["seat"]),
        dict(stem="2_post_reverse_S2IB_s52_yield_ok", row="post_reverse", task=pr_ok["task"], i=pr_ok["i"], seat=pr_ok["seat"]),
        dict(stem="3_orienting_S2IB_s52_drop", row="orienting_leader", task=or_det["task"], i=or_det["i"], seat=or_det["seat"]),
        dict(stem="4_orienting_S2IB_s52_follow_ok", row="orienting_leader", task=or_ok["task"], i=or_ok["i"], seat=or_ok["seat"]),
    ]
    with ProcessPoolExecutor(4) as ex:
        for line in ex.map(_rec_and_render, jobs):
            print(line, flush=True)


if __name__ == "__main__":
    main()
