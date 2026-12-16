"""Bitwise reference harness for the carry3d environment (speed work guard).

`record_all()` plays fixed-seed episodes through the full training env stack (`sb3_pair.PairEnv`,
`RobotVecEnv` + `VecNormalize`) and the bare `CarryingEnv`, with random actions and fixed small
deterministic policies, on the onepost, openfloor and corridor tasks, with and without the options that
touch the env (post-goal frame, lookahead, side-told, clearance band, soft contacts, time input, action
hold, symmetric normalizer, motor stiffness, lateral force). Every decision it records the observation,
reward, terminated / truncated flags, outcome and info, plus the full MuJoCo state (qpos, qvel, act forces)
and the env's telemetry. `tests/carry3d/data/bitwise_reference.npz` was written by this harness from the
code before the speed work (`python tests/carry3d/bitwise_harness.py --write`); the test asserts the
current code reproduces every array with np.array_equal.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "carry3d"))

REFERENCE = ROOT / "tests" / "carry3d" / "data" / "bitwise_reference.npz"
# info keys that only label what happened for the logs (never read by training), added after the reference was
# written; left out of the info comparison. Everything the env computes is still compared.
LOG_ONLY = ("scene",)

# The base One-Post recipe (docs/carry3d/COMPUTE.md "plain75"), as PairEnv keyword arguments.
PLAIN75 = dict(task="onepost", route_progress=True, trip_progress=True, route_margin=0.70,
               blocked_share=0.125, blocked_share_ramp=8_000_000, blocked_share_final=0.75,
               post_radius_max=0.70, lanes=16)


def goal_tug_policy(obs: np.ndarray, t: int, tug: bool = True) -> np.ndarray:
    """Drive the Bar toward the seen goal; with tug, every third 40-decision block also pull the ends
    apart along the Bar (detach practice) and turn. Deterministic in (obs, t)."""
    newest = obs[:, -120:] if obs.shape[1] >= 120 else obs
    goal = newest[:, 32:34].astype(np.float64) * 5.0
    act = np.zeros((2, 3), np.float64)
    act[:, :2] = np.clip(goal * 1.5, -1.0, 1.0)
    phase = (t // 40) % 3
    if tug and phase == 2:
        act[0, 1] -= 0.9
        act[1, 1] += 0.9
        act[:, 2] = 0.6
    return act.astype(np.float32)


def _policy(kind: str, seed: int):
    rng = np.random.default_rng(seed)
    if kind == "random":
        return lambda obs, t: rng.uniform(-1.3, 1.3, (2, 3)).astype(np.float32)
    if kind == "gentle":  # small random actions: long episodes (timeouts)
        return lambda obs, t: rng.uniform(-0.5, 0.5, (2, 3)).astype(np.float32)
    if kind == "goal":
        return lambda obs, t: goal_tug_policy(obs, t, tug=False)
    if kind == "tug":
        return goal_tug_policy
    raise ValueError(kind)


def _lane_state(env) -> dict[str, np.ndarray]:
    """Full physics + telemetry of a PairEnv's lane (after the step; the lane may have reset)."""
    lane = env.lane
    core = lane.env.env
    info = core.telemetry()
    d = core._data
    return {
        "qpos": d.qpos.copy(), "qvel": d.qvel.copy(), "qacc": d.qacc.copy(),
        "qfrc_applied": d.qfrc_applied.copy(), "xfrc_applied": d.xfrc_applied.copy(),
        "time": np.array([d.time]),
        "wrench": info.wrist_wrenches, "effort": info.motor_effort, "cmd": info.grasp_commands,
        "bar_pose": info.bar_pose, "bar_twist": info.bar_twist,
        "load": np.concatenate([info.wrist_force_norms, info.wrist_moment_norms,
                                info.peak_wrist_force_norms, info.peak_wrist_moment_norms]),
        "lane": np.array([lane.potential, lane.clearance, lane.physics_steps,
                          np.nan if lane.trip_scale is None else lane.trip_scale], np.float64),
        "contacts": np.array([core.active_contacts, core.soft_collision_steps, d.ncon], np.int64),
    }


def _stack(rows: list[dict]) -> dict[str, np.ndarray]:
    return {k: np.stack([r[k] for r in rows]) for k in rows[0]}


def record_pair(seed: int, decisions: int, policy: str, **kwargs) -> dict[str, np.ndarray]:
    import sb3_pair

    width = kwargs.pop("width", 4.8)
    env = sb3_pair.PairEnv(seed, width, 0.25, 1.0, **kwargs)
    act = _policy(policy, seed + 1)
    obs, _ = env.reset()
    rows, outcomes, infos = [], [], []
    first = obs.copy()
    for t in range(decisions):
        a = act(obs, t)
        obs, reward, term, trunc, info = env.step(a)
        row = {"obs": obs.copy(), "reward": np.array([reward], np.float64),
               "done": np.array([term, trunc], bool), **_lane_state(env)}
        rows.append(row)
        outcomes.append(info.get("outcome", ""))
        # "scene" (the finished trip's label, added Dec 17 for logging the BLOCKED ramp) postdates the reference
        infos.append(repr(sorted((k, v) for k, v in info.items() if k not in LOG_ONLY)))
        if term or trunc:
            obs, _ = env.reset()
            rows[-1]["reset_obs"] = obs.copy()
        else:
            rows[-1]["reset_obs"] = np.zeros_like(obs)
    out = _stack(rows)
    out["first_obs"] = first
    out["outcome"] = np.array(outcomes)
    out["info"] = np.array(infos)
    return out


def record_vec(seed: int, steps: int) -> dict[str, np.ndarray]:
    """Two One-Post lanes through RobotVecEnv + VecNormalize (symmetric normalizer), as training runs."""
    import sb3_pair
    import sb3_symmetric
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

    def make(i):
        return lambda: sb3_pair.PairEnv(seed * 10_000 + i, 4.8, 0.25, 1.0, **PLAIN75)

    venv = VecNormalize(sb3_pair.RobotVecEnv(DummyVecEnv([make(i) for i in range(2)])), gamma=0.998)
    sb3_symmetric.mirror_normalizer(venv)
    rng = np.random.default_rng(seed)
    first = venv.reset()
    rows, infos = [], []
    for _ in range(steps):
        obs, rew, done, info = venv.step(rng.uniform(-1, 1, (venv.num_envs, 3)).astype(np.float32))
        rows.append({"obs": obs.copy(), "raw": venv.get_original_obs().copy(), "reward": rew.copy(),
                     "raw_reward": venv.get_original_reward().copy(), "done": done.copy()})
        infos.append(repr([sorted((k, repr(v)) for k, v in i.items() if k not in LOG_ONLY) for i in info]))
    out = _stack(rows)
    out["first_obs"] = first
    out["info"] = np.array(infos)
    out["obs_mean"], out["obs_var"] = venv.obs_rms.mean.copy(), venv.obs_rms.var.copy()
    out["ret_var"] = np.atleast_1d(venv.ret_rms.var).copy()
    venv.close()
    return out


def record_core(seed: int, steps: int) -> dict[str, np.ndarray]:
    """Bare CarryingEnv (Pillar arena): motor stiffness, a lateral force pulse, soft collisions."""
    from cocarry.env import CarryingEnv

    env = CarryingEnv()
    env.soft_collisions = True
    rng = np.random.default_rng(seed)
    rows, outcomes = [], []
    obs = env.reset(seed)
    first = obs.copy()
    episode = 0
    for t in range(steps):
        if t % 37 == 5:
            env.set_lateral_force(int(t % 2), 25.0 * (1 - 2 * (t % 3 == 0)), 6)
        env.set_motor_stiffness((0.5, 0.9) if (t // 50) % 2 else (1.0, 0.3))
        a = rng.uniform(-1.2, 1.2, (2, 3))
        if (t // 60) % 2:
            a[:, 0] = 1.0  # drive into the pillar
        obs, outcome, info = env.step(a)
        d = env._data
        rows.append({"obs": obs.copy(), "qpos": d.qpos.copy(), "qvel": d.qvel.copy(),
                     "qacc": d.qacc.copy(), "xfrc_applied": d.xfrc_applied.copy(),
                     "qfrc_applied": d.qfrc_applied.copy(),
                     "wrench": info.wrist_wrenches, "effort": info.motor_effort,
                     "cmd": info.grasp_commands, "bar_twist": info.bar_twist,
                     "load": np.concatenate([info.wrist_force_norms, info.wrist_moment_norms,
                                             info.peak_wrist_force_norms, info.peak_wrist_moment_norms]),
                     "misc": np.array([info.step_count, info.time, info.contact_observed,
                                       env.soft_collision_steps, env.active_contacts], np.float64)})
        outcomes.append(outcome or "")
        if outcome is not None:
            episode += 1
            obs = env.reset(seed + episode)
    out = _stack(rows)
    out["first_obs"] = first
    out["outcome"] = np.array(outcomes)
    return out


CASES = {
    # name: (recorder, kwargs)
    "op_plain75_gentle": (record_pair, dict(seed=11, decisions=900, policy="gentle", **PLAIN75)),
    "op_plain75_goal": (record_pair, dict(seed=12, decisions=700, policy="goal", **PLAIN75)),
    "op_plain75_tug": (record_pair, dict(seed=21, decisions=300, policy="tug", **PLAIN75)),
    "op_pgf_look_side_goal": (record_pair, dict(seed=13, decisions=600, policy="goal",
                                                post_goal_frame=True, lookahead=True, side_told_frac=0.5,
                                                clearance_band=0.15, **PLAIN75)),
    "op_softcontact_timeobs_hold_goal": (record_pair, dict(seed=14, decisions=300, policy="goal",
                                                           soft_contact_cost=0.5, time_obs=True,
                                                           action_hold=2, **PLAIN75)),
    "corridor_goal": (record_pair, dict(seed=15, decisions=500, policy="goal", task="corridor",
                                        route_progress=True, trip_progress=True, route_margin=0.70)),
    "corridor_random": (record_pair, dict(seed=16, decisions=200, policy="random", task="corridor",
                                          route_progress=True, trip_progress=True, route_margin=0.70)),
    "openfloor_goal": (record_pair, dict(seed=17, decisions=400, policy="goal")),
    "openfloor_random": (record_pair, dict(seed=18, decisions=200, policy="random")),
    "vec_sym_plain75": (record_vec, dict(seed=19, steps=200)),
    "core_pillar": (record_core, dict(seed=20, steps=500)),
}


def record_all(names=None) -> dict[str, np.ndarray]:
    out = {}
    for name, (fn, kwargs) in CASES.items():
        if names is not None and name not in names:
            continue
        for k, v in fn(**dict(kwargs)).items():
            out[f"{name}/{k}"] = v
    return out


def compare(reference: dict, current: dict) -> list[str]:
    """Names of arrays that differ (bitwise), with the max abs difference for numeric ones."""
    bad = []
    for k in sorted(set(reference) | set(current)):
        if k not in reference or k not in current:
            bad.append(f"{k}: missing")
            continue
        a, b = reference[k], current[k]
        if a.shape != b.shape or a.dtype != b.dtype:
            bad.append(f"{k}: shape/dtype {a.shape}{a.dtype} vs {b.shape}{b.dtype}")
        elif a.dtype.kind in "fc":
            if not np.array_equal(a, b, equal_nan=True):
                bad.append(f"{k}: max abs diff {np.nanmax(np.abs(a.astype(np.float64) - b)):.3e}")
        elif not np.array_equal(a, b):
            bad.append(f"{k}: differs")
    return bad


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--write", action="store_true", help="(re)write the reference from the current code")
    p.add_argument("--out", type=Path, default=REFERENCE)
    p.add_argument("--summary", action="store_true", help="print outcome counts per case")
    a = p.parse_args()
    rec = record_all()
    if a.summary:
        from collections import Counter
        for name in CASES:
            key = f"{name}/outcome"
            if key in rec:
                print(name, dict(Counter(rec[key].tolist())))
            if f"{name}/info" in rec and name.startswith("vec"):
                print(name, sum("outcome" in s for s in rec[f"{name}/info"].tolist()), "episode ends")
    if a.write:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(a.out, **rec)
        print(f"wrote {a.out} ({a.out.stat().st_size / 1e6:.1f} MB, {len(rec)} arrays)")
    else:
        ref = dict(np.load(a.out))
        bad = compare(ref, rec)
        print("BITWISE OK" if not bad else "\n".join(bad))


if __name__ == "__main__":
    main()
