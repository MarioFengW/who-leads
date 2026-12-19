"""Replay a trained run on its held-out scenes and describe every trip.

    python scripts/tidycarry/analyze_run.py RUN_DIR [--n 64] [--kind empty-long] [--model PATH]
        [--out NAME] [--no-replays]

--model checkpoints/model_<N>_steps.zip loads the matching vecnormalize_<N>_steps.pkl. --out names
the folder under RUN_DIR (default analysis) so several models can be compared side by side.

Writes RUN_DIR/analysis/: replays/<kind>_<i>.json (top-down replays, 50 Hz frames), trips.jsonl
(one row per trip: outcome, scenario, distances, speeds, stalls, bumps, grip loss, carry angle,
post side), curve.json (training outcomes per 0.5M robot steps from outcomes.jsonl).

Scenarios (first that applies):
  success           stopped at the goal for 2 s
  grip_lost         a grip let go (detach) or the bar hit the floor
  collided          a collision ended the trip (spec v3 rule: fast contact or one lasting > 1 s)
  frozen            the bar centre travelled < 0.3 m in the whole trip
  at_goal_unsettled timeout, but the bar was inside the goal circle at some point
  stalled_partway   timeout after reaching < 90% of the way, last 5 s nearly still (< 0.05 m/s)
  wandering         timeout, still moving at the end, never reached the goal circle
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "src"))

from train_ppo import (  # noqa: E402
    EVAL_KEY,
    _obs,
    eval_kinds,
    eval_scenes,
    make_reader,
    run_params,
    task_of,
)

from who_leads.envs.tidycarry.env import TidyCarryEnv  # noqa: E402
from who_leads.envs.tidycarry.replay import make_replay  # noqa: E402
from who_leads.envs.tidycarry.scene import in_the_way  # noqa: E402


def post_side(scene, path: np.ndarray) -> str | None:
    """Which side of the start->goal line the bar centre passed the first obstacle: left/right."""
    if not scene.obstacles:
        return None
    s, g = np.asarray(scene.start_center), np.asarray(scene.goal)
    d = (g - s) / np.linalg.norm(g - s)
    c = np.asarray(scene.obstacles[0].center)
    along_post = (c - s) @ d
    along = (path - s) @ d
    near = np.abs(along - along_post) < 0.3
    if not near.any() or along.max() < along_post:
        return "not_reached"
    lateral = (path[near] - s) @ np.array((-d[1], d[0])) - (c - s) @ np.array((-d[1], d[0]))
    return "left" if lateral.mean() > 0 else "right"


def describe(env: TidyCarryEnv, info: dict, frames: list[dict], events: list[str]) -> dict:
    sc, p = env.scene, env.params
    pos = np.array([f["bar"]["pos"][:2] for f in frames])
    goal = np.asarray(sc.goal)
    dist = np.linalg.norm(pos - goal, axis=1)
    step = np.linalg.norm(np.diff(pos, axis=0), axis=1)
    speed = step / p.physics_dt
    d0 = float(dist[0])
    yaw = np.array([math.atan2(2 * (q[0] * q[3] + q[1] * q[2]), 1 - 2 * (q[2] ** 2 + q[3] ** 2))
                    for q in (f["bar"]["quat"] for f in frames)])
    moving = speed > 0.05
    carry_cos = None
    if moving.any():
        v = np.diff(pos, axis=0)[moving]
        axis = np.stack((np.cos(yaw[1:][moving]), np.sin(yaw[1:][moving])), axis=1)
        carry_cos = float(np.mean(np.abs(np.sum(v * axis, 1)) / np.linalg.norm(v, axis=1)))
    bumps = sorted({e.split(":", 1)[1] for e in events if e.startswith(("touch", "collision"))})
    detach = [e for e in events if e.startswith("detach")]
    last5 = speed[-250:] if len(speed) else np.zeros(1)
    row = {
        "seed": sc.seed, "outcome": info["outcome"], "time": round(info["time"], 2),
        "trip": round(d0, 2), "final_dist": round(float(dist[-1]), 2),
        "min_dist": round(float(dist.min()), 2),
        "progress": round(float((d0 - dist.min()) / d0), 2),
        "path_len": round(float(step.sum()), 2),
        "mean_speed_moving": round(float(speed[moving].mean()), 3) if moving.any() else 0.0,
        "still_share": round(float(1 - moving.mean()), 2) if len(moving) else 1.0,
        "first_move_s": round(float(np.argmax(moving) * p.physics_dt), 2) if moving.any() else None,
        "carry_lengthwise": round(carry_cos, 2) if carry_cos is not None else None,
        "turned_deg": round(float(np.degrees(np.abs(np.diff(np.unwrap(yaw))).sum())), 0),
        "bump_decisions": info["bump_decisions"], "bumped": bumps, "detach": detach,
        "touch_count": info.get("touch_count"), "collision_count": info.get("collision_count"),
        "contact_time": round(info.get("contact_time", 0.0), 3),
        "peak_wrench_last": np.round(info["peak_wrench_norm"], 2).tolist(),
        "entered_goal": bool((dist <= p.success_radius).any()),
        "end_speed": round(float(last5.mean()), 3),
        "blocked": bool(in_the_way(sc)) if sc.obstacles or sc.walls else False,
        "post_side": post_side(sc, pos),
    }
    o = info["outcome"]
    if o == "success":
        s = "success"
    elif o in ("detach", "drop"):
        s = "grip_lost"
    elif o == "collision":
        s = "collided"
    elif row["path_len"] < 0.3:
        s = "frozen"
    elif row["entered_goal"]:
        s = "at_goal_unsettled"
    elif row["progress"] < 0.9 and row["end_speed"] < 0.05:
        s = "stalled_partway"
    else:
        s = "wandering"
    row["scenario"] = s
    return row


LAUNCH_S = 4.0  # a grip loss or collision up to this trip time is a launch failure
LAUNCH_OUTCOMES = ("detach", "drop", "collision")


def phase(row: dict) -> str | None:
    """Where a trip failed (AUDIT-SPEC section 3), from a describe() row: None for a success;
    "launch" if it ended by detach, drop or collision at time <= LAUNCH_S; else "pass" if the bar
    never entered the goal circle, "settle" if it did. The row time is rounded to 0.01 s by
    describe(), so a trip that ended at 4.002 s counts as launch; that is accepted."""
    if row["outcome"] == "success":
        return None
    if row["outcome"] in LAUNCH_OUTCOMES and row["time"] <= LAUNCH_S:
        return "launch"
    return "settle" if row["entered_goal"] else "pass"


PHASES = ("launch", "pass", "settle")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--kind")
    ap.add_argument("--model")
    ap.add_argument("--out", default="analysis")
    ap.add_argument("--no-replays", action="store_true")
    ap.add_argument("--rules", default="spec", choices=("spec", "train"),
                    help="spec: the spec v3 robot and evaluation rules; train: the run's own")
    ap.add_argument("--scenes", default="spec", choices=("spec", "historical"),
                    help="spec: eval-layout test scenes; historical: the pre-v3 test set")
    ap.add_argument("--key", type=int, default=EVAL_KEY,
                    help="scene set: EVAL_KEY = test, SELECT_KEY = checkpoint picking")
    a = ap.parse_args()
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import VecNormalize

    run = Path(a.run_dir)
    cfg = json.loads((run / "cmd.txt").read_text().split("\n", 1)[1])
    params = run_params(cfg, a.rules)
    kinds = [a.kind] if a.kind else eval_kinds(cfg["scenes"])
    model = PPO.load(a.model or run / "model.zip", device="cpu")
    vn_path = run / "vecnormalize.pkl"
    if a.model and "model_" in Path(a.model).name:
        vn_path = Path(a.model).with_name(Path(a.model).name.replace("model_", "vecnormalize_")
                                          ).with_suffix(".pkl")
    with open(vn_path, "rb") as f:
        import pickle
        vn: VecNormalize = pickle.load(f)
    vn.training = False
    out = run / a.out
    (out / "replays").mkdir(parents=True, exist_ok=True)
    rows = []
    for kind in kinds:
        env = TidyCarryEnv(task_of(kind), params, record=True)
        mem = make_reader(cfg)
        for i, sc in enumerate(eval_scenes(kind, a.n, params, a.key, a.scenes)):
            obs, info = env.reset(scene=sc)
            if mem:
                mem.reset()
            events: list[str] = []
            while True:
                o = mem.obs(_obs(env, obs)) if mem else _obs(env, obs)
                act, _ = model.predict(vn.normalize_obs(o), deterministic=True)
                obs, _, term, trunc, info = env.step(act)
                if mem:
                    mem.push(obs, np.clip(act, -1.0, 1.0))
                events += info["events"]
                if term or trunc:
                    break
            row = {"kind": kind, "i": i, **describe(env, info, env.frames, events)}
            rows.append(row)
            if not a.no_replays:
                rep = make_replay(env, agents=[run.name, run.name], commit="analysis")
                (out / "replays" / f"{kind}_{i:03d}.json").write_text(json.dumps(rep))
    (out / "trips.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    curve = {}
    for line in open(run / "outcomes.jsonl"):
        r = json.loads(line)
        b = curve.setdefault(round(math.floor(r["robot_steps"] / 500_000) * 0.5, 1),
                             {"episodes": 0, "success": 0, "detach": 0, "timeout": 0, "bumped": 0})
        for k in b:
            b[k] += r.get(k, 0)
    (out / "curve.json").write_text(json.dumps(curve))
    counts = {}
    for r in rows:
        counts[r["scenario"]] = counts.get(r["scenario"], 0) + 1
    print(run.name, json.dumps(counts))


if __name__ == "__main__":
    main()
