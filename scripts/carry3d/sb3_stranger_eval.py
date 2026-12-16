"""Eval-only stranger pairing: two DIFFERENT saved sb3_pair models share one bar.

Mover end 0 acts from model A, end 1 from model B; each normalizes its own row of the
observation with its OWN VecNormalize statistics. Both end assignments are run
(A at end 0, then B at end 0), so per-end conventions are not hidden (lesson 0012).
A model is given as RUN_DIR (final model.zip + vecnormalize.pkl) or RUN_DIR:STEPS
(checkpoints/model_<STEPS>_steps.zip + model_vecnormalize_<STEPS>_steps.pkl).

usage: sb3_stranger_eval.py A B OUT_JSON [--modes ...] [--eval-goals ...] [--scenes 16]
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, "scripts/carry3d")
from stable_baselines3 import PPO  # noqa: E402
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize  # noqa: E402

from cocarry.env import FRAME_SIZE, HISTORY_FRAMES  # noqa: E402
from sb3_pair import FAILURES, PairEnv, RobotVecEnv, compass_cells  # noqa: E402


class Agent:
    """One end's controller: a saved model with its own normalization; '@mirror' plays it
    in the y-mirrored world (cocarry.doorway.mirror_doorway_observation on own frames; twist (vx, -vy, -w)).
    `act` takes the model's own observation layout; rollouts use a Seat, which builds that layout."""

    def __init__(self, model, venv, mirror=False):
        self.model, self.venv, self.mirror = model, venv, mirror
        self.time_obs, self.frame_history = False, HISTORY_FRAMES
        self.recurrent = getattr(model.policy, "lstm_actor", None) is not None if model is not None else False
        self.stochastic = False  # True: sample actions (see onepost_eval --sample-std)
        self.post_range = None  # limited-range post sensing the model was trained with (from its normalizer)
        self.post_fade, self.post_geometry = 0.0, "footprint"
        self.post_goal_frame = self.lookahead = False  # extra inputs the model was trained with (its normalizer)
        self.blank_parked = False  # trained with --blank-parked: parked-box slots zeroed here (its normalizer)

    def _in(self, row):
        from sb3_pair import check_obs_features
        check_obs_features(row, self.post_goal_frame, self.lookahead, absent=False)  # rows lacking a trained input
        if self.post_range is not None:  # per frame, from the frame's own numbers: same as training
            from sb3_pair import mask_far_post
            row = mask_far_post(row, self.post_range, self.post_fade, self.post_geometry)
        from sb3_pair import blank_parked_slots, check_parked_present
        if self.blank_parked:  # every frame, as PairEnv does in training (the evaluator's env keeps the boxes)
            row = blank_parked_slots(row)
        else:
            check_parked_present(row)  # a model trained with the boxes refuses env rows that lack them
        if self.mirror:
            from cocarry.doorway import mirror_doorway_observation
            extra = row.size % FRAME_SIZE  # 1 with --time-obs: time left is mirror-invariant
            frames = row[:row.size - extra]
            row = np.concatenate([mirror_doorway_observation(frames.reshape(-1, FRAME_SIZE)).ravel(),
                                  row[row.size - extra:]])
        return self.venv.normalize_obs(row)

    def _out(self, a):
        return a * np.array((1.0, -1.0, -1.0), np.float32) if self.mirror else a

    def act(self, row):
        """Feed-forward models: one action for the model's own observation layout."""
        if self.recurrent:
            raise ValueError("recurrent model: use act_recurrent (or a Seat), which carries the LSTM state")
        return self._out(self.model.predict(self._in(row), deterministic=not self.stochastic)[0])

    def act_recurrent(self, row, state, episode_start: bool):
        """Recurrent models: (action, next state); episode_start resets the LSTM state."""
        if not self.recurrent:
            raise ValueError("feed-forward model: use act")
        a, state = self.model.predict(self._in(row)[None], state=state,
                                      episode_start=np.array([episode_start]), deterministic=not self.stochastic)
        return self._out(a[0]), state


class Seat:
    """One bar end for one episode: feeds `agent` the observation layout it was trained on
    (its own last-N-frames history, plus the time left if trained with --time-obs), built from
    the env's default observation row, so models with different layouts can share one bar.
    The history starts with the first frame repeated, as the env and PairEnv do."""

    def __init__(self, agent):
        self.agent, self._hist, self._state = agent, None, None

    def act(self, row, left):
        latest = np.asarray(row, np.float32).reshape(-1, FRAME_SIZE)[-1]
        if self._hist is None:
            self._hist = np.repeat(latest[None], self.agent.frame_history, axis=0)
        else:
            self._hist = np.concatenate([self._hist[1:], latest[None]])
        own = self._hist.ravel()
        if self.agent.time_obs:
            own = np.append(own, np.float32(left))
        if self.agent.recurrent:  # this end's own LSTM state, reset at its first decision
            a, self._state = self.agent.act_recurrent(own, self._state, self._state is None)
            return a
        return self.agent.act(own)


def time_left(env):
    """Fraction of the episode's decision limit left, as PairEnv's --time-obs input."""
    e = env.lane.env
    return 1.0 - e.decision_steps / e.max_decision_steps


def load(spec: str):
    spec, _, flag = spec.partition("@")
    model, venv = _load(spec)
    agent = Agent(model, venv, mirror=flag == "mirror")
    agent.time_obs, agent.frame_history = venv.time_obs, venv.frame_history
    from sb3_pair import check_sidecar, vecnorm_post_sense
    agent.post_range, agent.post_fade, agent.post_geometry = vecnorm_post_sense(venv, spec)
    from sb3_pair import vecnorm_action_hold
    agent.action_hold = vecnorm_action_hold(venv)
    from sb3_pair import vecnorm_obs_features
    agent.post_goal_frame, agent.lookahead = vecnorm_obs_features(venv, spec)
    from sb3_pair import vecnorm_blank_parked
    agent.blank_parked = vecnorm_blank_parked(venv, spec)
    check_sidecar(Path(spec.partition(":")[0]), agent.post_range)
    return agent


def _load(spec: str):
    run, _, steps = spec.partition(":")
    run = Path(run)
    if steps:
        zip_, pkl = (run / "checkpoints" / f"model_{steps}_steps.zip",
                     run / "checkpoints" / f"model_vecnormalize_{steps}_steps.pkl")
    else:
        zip_, pkl = run / "model.zip", run / "vecnormalize.pkl"
    import pickle

    with open(pkl, "rb") as f:
        venv = pickle.load(f)
    dim = venv.obs_rms.mean.shape[-1]
    if dim % FRAME_SIZE not in (0, 1):
        raise ValueError(f"{pkl}: observation width {dim} is neither frames nor frames + time left")
    time_obs = dim % FRAME_SIZE == 1  # trained with --time-obs
    frames = dim // FRAME_SIZE  # trained with --frame-history when not 4
    venv.set_venv(RobotVecEnv(DummyVecEnv([lambda: PairEnv(
        0, 4.8, 0.25, 1.0, time_obs=time_obs, frame_history=frames)])))
    venv.training = False
    venv.time_obs, venv.frame_history = time_obs, frames
    import json
    import zipfile

    with zipfile.ZipFile(zip_) as z:
        policy_class = json.loads(z.read("data")).get("policy_class", {})
    module = policy_class.get("__module__", "") if isinstance(policy_class, dict) else ""
    recurrent = module.startswith("sb3_contrib.common.recurrent")
    if recurrent:
        from sb3_contrib import RecurrentPPO
        return RecurrentPPO.load(zip_, device="cpu"), venv
    return PPO.load(zip_, device="cpu"), venv


def run_pair(ends, mode, goal, scenes, seed=777, start_goal=None):
    out, ok25, forces, arrive, ends_d = Counter(), 0, [], [], []
    from sb3_pair import agreed_obs_features
    if any(agreed_obs_features(ends).values()):
        raise ValueError("--post-goal-frame / --lookahead models are One-Post models: use onepost_eval.py")
    for k in range(scenes):
        env = PairEnv(seed * 1000 + k, 4.8, 0.25, 1.0, goal_y=goal, info_mode=mode,
                      start_goal=start_goal)
        obs, _ = env.reset()
        seats = [Seat(agent) for agent in ends]
        steps = 0
        while True:
            left = time_left(env)
            action = np.stack([seat.act(obs[end], left) for end, seat in enumerate(seats)])
            obs, _, term, trunc, info = env.step(action)
            steps += 1
            if term or trunc:
                break
        xy, outcome = env.last_bar_xy, info["outcome"]
        out[outcome] += 1
        gx, gy = env.lane.env.goal_center
        ends_d.append(float(np.hypot(xy[0] - gx, xy[1] - gy)))
        if outcome not in FAILURES and ends_d[-1] <= 0.25:
            ok25 += 1
        if outcome == "success":
            arrive.append(steps)
        forces.append(float(np.percentile(env.step_forces, 95)))
    return {"ok25": ok25, "trials": scenes, **out,
            "p95_wrist_force_n": float(np.mean(forces)), "end_dist_m": float(np.mean(ends_d)),
            "mean_decisions_to_dock": float(np.mean(arrive)) if arrive else None}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("a")
    p.add_argument("b")
    p.add_argument("out", type=Path)
    p.add_argument("--modes", nargs="+", default=["both", "informed_minus", "informed_plus"])
    p.add_argument("--eval-goals", type=float, nargs="+", default=[-0.9, -0.45, 0.0, 0.45, 0.9])
    p.add_argument("--scenes", type=int, default=16)
    p.add_argument("--any-direction", action="store_true",
                   help="use sb3_pair's 8 compass directions x 0.8/1.6 m cells instead of spots")
    a = p.parse_args()
    models = {"A": load(a.a), "B": load(a.b)}
    rows = []
    for order in ("AB", "BA"):
        ends = [models[order[0]], models[order[1]]]
        for mode in a.modes:
            cells = (compass_cells() if a.any_direction
                     else [(g, None) for g in a.eval_goals])
            for cell, sg in cells:
                goal = None if a.any_direction else cell
                r = run_pair(ends, mode, goal, a.scenes, start_goal=sg)
                rows.append({"end0": order[0], "end1": order[1], "mode": mode,
                             "goal_y": goal, **({"cell": cell} if a.any_direction else {}), **r})
                print(order, mode, cell, r["ok25"], flush=True)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps({"A": a.a, "B": a.b, "rows": rows}, indent=1) + "\n")


if __name__ == "__main__":
    main()
