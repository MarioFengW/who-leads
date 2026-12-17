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
        self.fast = None  # FastActor (enable_fast_act; evaluators only): same actions without predict's overhead

    def _normalize(self, row):
        fast = getattr(self, "fast", None)  # objects built without __init__ (tests, old pickles) have none
        return fast.normalize(row) if fast is not None else self.venv.normalize_obs(row)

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
        return self._normalize(row)

    def _out(self, a):
        return a * np.array((1.0, -1.0, -1.0), np.float32) if self.mirror else a

    def act(self, row):
        """Feed-forward models: one action for the model's own observation layout."""
        if self.recurrent:
            raise ValueError("recurrent model: use act_recurrent (or a Seat), which carries the LSTM state")
        obs = self._in(row)
        fast = getattr(self, "fast", None)
        if fast is not None and not self.stochastic:
            a = fast.act(obs)
            if a is not None:
                return self._out(a)
        return self._out(self.model.predict(obs, deterministic=not self.stochastic)[0])

    def act_recurrent(self, row, state, episode_start: bool):
        """Recurrent models: (action, next state); episode_start resets the LSTM state."""
        if not self.recurrent:
            raise ValueError("feed-forward model: use act")
        a, state = self.model.predict(self._in(row)[None], state=state,
                                      episode_start=np.array([episode_start]), deterministic=not self.stochastic)
        return self._out(a[0]), state


class FastActor:
    """Deterministic actions of a feed-forward SB3 MlpPolicy (diagonal Gaussian, no squashing) for one
    observation row, running the SAME torch ops in the same order as model.predict(obs, deterministic=True):
    float32 tensor of shape (1, D) -> each layer of mlp_extractor.policy_net -> action_net (the Gaussian mean is
    the deterministic action) -> clip to the action space -> drop the batch axis. It skips predict's per-call
    overhead (set_training_mode over every module, autograd, building the distribution object), which was about
    a fifth of an eval's time. Normalization is VecNormalize.normalize_obs with sqrt(var + eps) computed once.
    Both are bit-for-bit identical to the slow path (tests/carry3d/test_eval_fast.py). Only evaluators opt in
    (enable_fast_act); sampled (stochastic) and recurrent agents keep model.predict."""

    def __init__(self, model, venv):
        import gymnasium as gym
        import torch
        from stable_baselines3.common.distributions import DiagGaussianDistribution
        from stable_baselines3.common.policies import ActorCriticPolicy
        from stable_baselines3.common.running_mean_std import RunningMeanStd
        from stable_baselines3.common.torch_layers import FlattenExtractor, MlpExtractor

        policy = model.policy
        if (type(policy) is not ActorCriticPolicy or type(policy.mlp_extractor) is not MlpExtractor
                or type(policy.pi_features_extractor) is not FlattenExtractor
                or type(policy.action_dist) is not DiagGaussianDistribution or policy.squash_output
                or not isinstance(policy.observation_space, gym.spaces.Box)
                or len(policy.observation_space.shape) != 1  # 1-D Box: preprocess_obs is just .float()
                or not isinstance(policy.mlp_extractor.policy_net, torch.nn.Sequential)
                or policy.device.type != "cpu"):
            raise ValueError("FastActor: not a plain feed-forward MlpPolicy")
        policy.set_training_mode(False)  # what every predict call does first
        layers = [*policy.mlp_extractor.policy_net, policy.action_net]
        if any(m._forward_hooks or m._forward_pre_hooks or list(m.children()) for m in layers):
            raise ValueError("FastActor: hooks or nested modules in the policy layers")
        self._torch, self._layers = torch, [m.forward for m in layers]
        self._obs_shape = policy.observation_space.shape
        self._low, self._high = policy.action_space.low, policy.action_space.high
        self._act_shape = policy.action_space.shape
        self._norm = None  # None: fall back to venv.normalize_obs
        if venv.norm_obs and isinstance(venv.obs_rms, RunningMeanStd):
            self._norm = (venv.obs_rms.mean, np.sqrt(venv.obs_rms.var + venv.epsilon), venv.clip_obs)
        self._venv = venv

    def normalize(self, row):
        if self._norm is None:
            return self._venv.normalize_obs(row)
        mean, std, clip = self._norm
        return np.clip((row - mean) / std, -clip, clip).astype(np.float32)

    def act(self, obs):
        """The deterministic action for one (unbatched) observation; None = shape predict handles itself."""
        obs = np.array(obs)
        if obs.shape != self._obs_shape:
            return None
        torch = self._torch
        with torch.no_grad():
            x = torch.as_tensor(obs.reshape((-1, *self._obs_shape))).float()
            for f in self._layers:
                x = f(x)
        a = x.cpu().numpy().reshape((-1, *self._act_shape))
        return np.clip(a, self._low, self._high).squeeze(axis=0)


def enable_fast_act(agent) -> bool:
    """Evaluators: give `agent` a FastActor when its model allows one (see FastActor); True if it did."""
    if not isinstance(agent, Agent) or agent.recurrent or agent.model is None:
        return False
    try:
        agent.fast = FastActor(agent.model, agent.venv)
    except ValueError:
        agent.fast = None
    return agent.fast is not None


class Seat:
    """One bar end for one episode: feeds `agent` the observation layout it was trained on
    (its own last-N-frames history, plus the time left if trained with --time-obs), built from
    the env's default observation row, so models with different layouts can share one bar.
    The history starts with the first frame repeated, as the env and PairEnv do."""

    def __init__(self, agent, waypoint_ok=False):
        # a model that reads the waypoint (slot 6) needs an evaluator that writes it (waypoint_ok); others would
        # show it "no spot" on every trip without saying so, so they are refused here
        if getattr(agent, "waypoint", False) and not waypoint_ok:
            raise ValueError("this model reads the private waypoint input (slot 6); this evaluator does not provide "
                             "it (use onepost_eval.py --waypoint-cases)")
        self.agent, self._hist, self._state = agent, None, None

    def act(self, row, left):
        latest = np.asarray(row, np.float32).reshape(-1, FRAME_SIZE)[-1]
        if not getattr(self.agent, "waypoint", False):  # trained without it (or --waypoint-hidden): slot 6 was always 0
            from cocarry.waypoint import WAYPOINT_SLOT
            if latest[WAYPOINT_SLOT].any():
                latest = latest.copy()
                latest[WAYPOINT_SLOT] = 0.0
        elif not getattr(self.agent, "waypoint_done_flag", False):  # trained without --waypoint-done-flag: 103 was 0
            from cocarry.waypoint import DONE_INDEX
            if latest[DONE_INDEX]:
                latest = latest.copy()
                latest[DONE_INDEX] = 0.0
        if self._hist is None:
            self._hist = np.repeat(latest[None], self.agent.frame_history, axis=0)
        else:
            self._hist = np.concatenate([self._hist[1:], latest[None]])
        own = self._hist.ravel()
        if getattr(self.agent, "waypoint_newest_only", False):  # legacy layout: slot 6 only in the newest frame
            from cocarry.waypoint import WAYPOINT_SLOT
            hist = self._hist.copy()
            hist[:-1, WAYPOINT_SLOT] = 0.0
            own = hist.ravel()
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
    from sb3_pair import vecnorm_waypoint, waypoint_done_flag, waypoint_hidden, waypoint_trained_cases
    record = vecnorm_waypoint(venv)
    # waypoint = reads waypoint slot 6 (cocarry.waypoint). A --waypoint-hidden model was trained with the bonus but
    # slot 6 always 0: it does not read the spot (Seat keeps its slot 6 at 0), yet is scored per waypoint case.
    agent.waypoint_hidden = waypoint_hidden(record)
    agent.waypoint = record is not None and not agent.waypoint_hidden
    agent.waypoint_cases = waypoint_trained_cases(record)  # cases trained with a share > 0 ([] = no waypoint)
    agent.waypoint_done_flag = agent.waypoint and waypoint_done_flag(record)  # reads slot-6 entry 103 (hit = 1)
    # a model trained before the waypoint frame-history fix (review finding 5) saw slot 6 in its newest frame only:
    # Seat clears slot 6 in its older frames, so it sees exactly what it saw in training
    from sb3_pair import WAYPOINT_FRAMES, waypoint_legacy_layout
    if record is not None and record.get("frames", WAYPOINT_FRAMES) != WAYPOINT_FRAMES:
        raise ValueError(f"{spec}: unknown waypoint frame layout {record.get('frames')!r}; refusing rather than "
                         "guessing what it saw")
    agent.waypoint_newest_only = agent.waypoint and waypoint_legacy_layout(
        record, agent.post_goal_frame, agent.lookahead, agent.action_hold, agent.frame_history)
    from sb3_pair import vecnorm_task
    agent.task = vecnorm_task(venv)  # None = saved before tasks were recorded (legacy One-Post / corridor)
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
    d = vars(venv)  # getattr on an unpickled VecNormalize recurses for a missing attribute
    if d.get("obs_rms") is not None:
        dim = d["obs_rms"].mean.shape[-1]
    elif d.get("observation_space") is not None:  # saved with --no-obs-norm (no statistics)
        dim = d["observation_space"].shape[-1]
    else:
        raise ValueError(f"{pkl}: neither observation statistics nor an observation space; cannot tell the input width")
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
    for name, m in models.items():  # this tool runs Open Floor scenes
        if getattr(m, "task", None) not in (None, "openfloor") or getattr(m, "waypoint", False):
            p.error(f"{name}: trained on --task {m.task}{' with the waypoint' if m.waypoint else ''}; this tool "
                    "runs the Open Floor only (use onepost_eval.py / onepost_cross_eval.py)")
    for m in models.values():
        enable_fast_act(m)  # same actions, less per-decision overhead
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
