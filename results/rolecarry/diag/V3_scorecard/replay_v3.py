"""Record Scorecard v3 key-3 episodes in trace.py's npz + replay.json format (verifying exact
outcome match with key3_part1/2.jsonl) and render MP4s via scripts/rolecarry/trace.py render.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
sys.path.insert(0, str(HERE))
import v3  # noqa: E402


def record_one(job: dict, out_dir: Path) -> Path:
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    import torch

    torch.set_num_threads(1)
    if not v3._S:
        v3._init()

    from who_leads.envs.tidycarry.params import Params
    from who_leads.envs.tidycarry.scene import test_scenes
    from who_leads.rolecarry.evaluation import RoleScenario, run_episode, scenario
    from who_leads.rolecarry.partners import EFFICIENT, LEADER, PASSIVE, TESTING

    p = Params()
    key, seed, pool = job.get("key", 3), job.get("seed", 7), job.get("pool", 64)
    if key in (0, 2):
        raise ValueError("Forbidden key")
    row, task, i, seat = job["row"], job["task"], job["i"], job["seat"]
    k = v3.TASKS.index(task)

    v3._CFG.clear()
    v3._REC.clear()
    forced = None
    if row in ("follower", "leader>follower", "sudden_stop"):
        rank = i
        scene = test_scenes(task, 16, key=key)[i]
        rng_seed = seed + 1000 * k + i
        if row == "follower":
            cfg = {"mode": "none", "smooth": False}
            role = scenario("follower")
        elif row == "leader>follower":
            cfg = {"mode": "sw1", "smooth": True, "f1": v3._stratified_sw1(key, seed, k, rank)}
            role = RoleScenario(LEADER, TESTING, "strong", PASSIVE, None)
        else:
            cfg = {"mode": "sudden_stop", "smooth": False, "f1": v3._stratified_sw1(key, seed, k, rank)}
            role = RoleScenario(PASSIVE, EFFICIENT, None, PASSIVE, None)
    else:
        picked = v3._pick_decision_scenes(key, 16, pool)
        match = [x for x in picked if x[1] == task and x[2] == i]
        if not match:
            raise ValueError(f"Scene {(task, i)} not in picked decision scenes")
        _, _, _, rank, forced_str = match[0]
        forced = {int(jk): v for jk, v in forced_str.items()}
        scene = test_scenes(task, pool, key=key)[i]
        rng_seed = seed + 1000 * k + i
        if row.startswith("detour_"):
            cfg = {"mode": "none", "smooth": False}
            role = scenario("leader_" + row[7:])
        elif row == "follower>leader":
            cfg = {"mode": "sw1", "smooth": True, "f1": v3._stratified_sw1(key, seed, k, rank)}
            role = RoleScenario(PASSIVE, TESTING, None, LEADER, "strong")
        elif row == "F>L>F":
            f1, f2 = v3._stratified_sw2(key, seed, k, rank)
            cfg = {"mode": "sw2", "smooth": True, "f1": f1, "f2": f2}
            role = RoleScenario(PASSIVE, TESTING, None, LEADER, "strong")
        elif row == "L>F>L":
            f1, f2 = v3._stratified_sw2(key, seed, k, rank)
            cfg = {"mode": "sw2", "smooth": True, "f1": f1, "f2": f2}
            role = RoleScenario(LEADER, TESTING, "strong", PASSIVE, None)
        else:
            raise ValueError(row)

    v3._CFG.update(cfg)
    routes = v3._S["cache"].get(scene)
    subj = v3._subject(job["label"], job["ckpt"])
    log = {"sv": [], "a": [], "pc": []}
    act0 = subj.act

    def wrapped_act(view):
        a = np.clip(np.asarray(act0(view), float), -1, 1)
        log["sv"].append(view)
        log["a"].append(a)
        part = v3._S["om"].HOLDER.get("partner")
        log["pc"].append(np.asarray(part.last_cmd, float).copy() if part is not None else np.zeros(3))
        return a

    subj.act = wrapped_act
    try:
        out = run_episode(
            scene,
            routes,
            seat,
            subj,
            role=role,
            tier="train",
            rng_seed=rng_seed,
            forced_sides=forced,
            leader_ctl="geo",
            record=True,
        )
    finally:
        subj.act = act0

    goal = np.asarray(scene.goal, float)
    cols = {
        c: []
        for c in ("t", "bar", "dist", "edist", "speed", "a", "a_world", "p_cmd", "f_own", "f_partner", "f_own_xy", "bumped")
    }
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
    arr = {c: np.asarray(val) for c, val in cols.items()}
    rp = out["replay"]
    every = max(1, int(round(p.decision_dt / rp["dt"])))
    rp["frames"] = rp["frames"][::every]
    meta = dict(
        subject=job["label"],
        task=task,
        bank_index=i,
        start_skip=0.0,
        fam0=row,
        kind=out["outcome"],
        time=len(arr["t"]) * p.decision_dt,
        seat=seat,
        t_sw1=v3._REC.get("t_sw1"),
        t_sw2=v3._REC.get("t_sw2"),
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = job["stem"]
    npz = out_dir / f"{stem}.npz"
    np.savez_compressed(npz, meta=json.dumps(meta), **arr)
    (out_dir / f"{stem}.replay.json").write_text(json.dumps(rp))
    print(
        f"{stem}: outcome={out['outcome']} time={out['time']:.1f}s "
        f"t_sw1={v3._REC.get('t_sw1')} t_sw2={v3._REC.get('t_sw2')} "
        f"d_end={arr['edist'][-1]:.2f}m maxF={np.max(arr['f_own']):.1f}N",
        flush=True,
    )
    return npz


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(HERE / "videos"))
    ap.add_argument("--render", action="store_true")
    a = ap.parse_args()
    out_dir = Path(a.out)
    jobs = [
        dict(stem="1a_f2l_S2GB_s61_drop_T1_17_s0", label="S2GB_s61", ckpt="runs/rolecarry/S2GB_s61/final.pt", row="follower>leader", task="T1", i=17, seat=0),
        dict(stem="1b_f2l_S2IB_s52_yield_T1_17_s0", label="S2IB_s52", ckpt="runs/rolecarry/S2IB_s52/final.pt", row="follower>leader", task="T1", i=17, seat=0),
        dict(stem="2_FLF_S2IB_s52_ok_T1_02_s0", label="S2IB_s52", ckpt="runs/rolecarry/S2IB_s52/final.pt", row="F>L>F", task="T1", i=2, seat=0),
        dict(stem="3_LFL_S2IB_s52_ok_T1_02_s0", label="S2IB_s52", ckpt="runs/rolecarry/S2IB_s52/final.pt", row="L>F>L", task="T1", i=2, seat=0),
        dict(stem="4a_follower_S2IB_s52_tout_T4_13_s1", label="S2IB_s52", ckpt="runs/rolecarry/S2IB_s52/final.pt", row="follower", task="T4", i=13, seat=1),
        dict(stem="4b_follower_S2GB_s65_ok_T4_13_s1", label="S2GB_s65", ckpt="runs/rolecarry/S2GB_s65/final.pt", row="follower", task="T4", i=13, seat=1),
    ]
    npzs = [record_one(j, out_dir) for j in jobs]
    if a.render:
        for npz in npzs:
            subprocess.run(
                [sys.executable, str(REPO / "scripts/rolecarry/trace.py"), "render", str(npz), "--every", "3"],
                check=True,
            )


if __name__ == "__main__":
    main()
