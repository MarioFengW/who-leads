"""Partner pool on One-Post: sb3_pair.py --partner pool --partner-specs SPEC [SPEC ...] [--block K].

Ported from co-carry-lab dev/openfloor (scripts/doorway/sb3_pool.py + sb3_habit.HabitBlockEnv), with the
One-Post per-end inputs of onepost_cross_eval.

Training: EVERY lane is a pool lane (no self-play lanes). Each physics lane is ONE learner environment
(PPO sees --lanes environments, not 2 x --lanes). Per block, from the lane's own random stream
(SeedSequence([lane seed, 11]), independent of the scene draws; lesson 0048): the learner's Bar end (0 or 1),
one partner from --partner-specs (uniform), and mirrored with probability 0.5. All three are fixed for the
block and never shown to the learner. --block K (default 1 = a fresh draw every episode): inside a block a
carry's end is hidden from PPO (the next carry's first observation comes back with done False); only the K-th
carry ends the episode (success / failure terminated, timeout truncated), as on open floor.

The learner's observation is exactly its own PairEnv row (the same row its Bar end gets in self-play), so
its inputs, normalizer and any --symmetric mirror map are unchanged.

Partners are frozen saved robots loaded with sb3_stranger_eval.load, exactly as the evaluators load them: each
normalizes with ITS OWN VecNormalize statistics and gets the inputs IT was trained with, computed from its
own row of the shared lane (partner_frame):
- post-goal-frame (obstacle slot 3): onepost.post_goal_frame_slot of its own newest frame if it was trained
  with --post-goal-frame, else zeros (as onepost_cross_eval.own_row);
- lookahead (slot 4): onepost.lookahead_slot from the lane's state at this decision, its own row, if trained
  with --lookahead (what PairEnv._add_features writes in training), else zeros;
- side-told input (sidetold.SIDE_INDEX = 96): held at 0 (= untold) for every partner;
- frame history / time left / limited post range / blanked boxes: its own, via Seat and Agent._in.
Mirrored partners act in the y-mirrored world as '@mirror' in the evaluators (Agent.mirror: frames through
cocarry.doorway.mirror_doorway_observation after the inputs above are written, action (vx, -vy, -w)).
Partners act deterministically (model.predict(deterministic=True)), as the evaluators and open floor.

Every finished carry's info carries partner (name), partner_idx, mirror, learner_end and carry
(sb3_pair.OutcomeLog splits training success by partner, mirror and learner end).
"""
import contextlib
import copy
import hashlib
import json
import random
import sys
import types
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch as th

_HERE = str(Path(__file__).resolve().parent)
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from cocarry import onepost as op  # noqa: E402
from cocarry.env import FRAME_SIZE  # noqa: E402
from cocarry.sidetold import SIDE_INDEX  # noqa: E402

PARTNER_STREAM = 11  # SeedSequence([lane seed, 11]): learner end, partner and mirror draws (as open floor)
MIRROR_P = 0.5


@contextlib.contextmanager
def keep_global_rng():
    """PPO.load reseeds Python's, NumPy's and torch's global random streams; restore them afterwards."""
    import torch

    py, np_state, th = random.getstate(), np.random.get_state(), torch.get_rng_state()
    try:
        yield
    finally:
        random.setstate(py)
        np.random.set_state(np_state)
        torch.set_rng_state(th)


def parse_spec(item: str) -> tuple[str, str]:
    """NAME=SPEC or SPEC (SPEC = RUN_DIR or RUN_DIR:STEPS) -> (name, spec); the name defaults to the run folder's
    name (plus :STEPS)."""
    name, eq, spec = item.partition("=")
    if not eq:
        spec = item
        run, _, steps = spec.partition(":")
        name = Path(run.rstrip("/")).name + (f":{steps}" if steps else "")
    return name, spec


def spec_files(spec: str) -> tuple[Path, Path]:
    run, _, steps = spec.partition(":")
    run = Path(run)
    if steps:
        return (run / "checkpoints" / f"model_{steps}_steps.zip",
                run / "checkpoints" / f"model_vecnormalize_{steps}_steps.pkl")
    return run / "model.zip", run / "vecnormalize.pkl"


def check_spec(item: str) -> None:
    name, spec = parse_spec(item)
    if "@" in spec or spec.startswith("script:"):
        raise SystemExit(f"partner spec {item!r}: give [NAME=]RUN_DIR or RUN_DIR:STEPS (no script:, no @mirror; "
                         "mirroring is drawn per block)")
    for f in spec_files(spec):
        if not f.is_file():
            raise SystemExit(f"partner spec {item!r}: {f} not found")


def load_partners(items):
    """(names, agents): sb3_stranger_eval agents (own normalizer and input flags), loaded without touching the
    caller's global random streams."""
    import sb3_stranger_eval as se

    names, agents = [], []
    with keep_global_rng():
        for item in items:
            name, spec = parse_spec(item)
            names.append(name)
            agents.append(se.load(spec))
    if len(set(names)) != len(names):
        raise SystemExit(f"partner names must differ: {names}")
    return names, agents


def partner_frame(agent, frame, lookahead_row=None) -> np.ndarray:
    """One partner's newest frame (FRAME_SIZE numbers) with the inputs IT was trained with (module docstring)."""
    f = np.array(frame, np.float32, copy=True).reshape(FRAME_SIZE)
    f[op.GOAL_FRAME_SLOT] = op.post_goal_frame_slot(f) if agent.post_goal_frame else 0.0
    if agent.lookahead:
        if lookahead_row is None:
            raise ValueError("a --lookahead partner needs the lane's lookahead row")
        f[op.LOOKAHEAD_SLOT] = lookahead_row
    else:
        f[op.LOOKAHEAD_SLOT] = 0.0
    f[SIDE_INDEX] = 0.0  # untold
    if not getattr(agent, "waypoint", False):  # trained without the waypoint: its slot 6 was always 0
        from cocarry.waypoint import WAYPOINT_SLOT
        f[WAYPOINT_SLOT] = 0.0
    elif not getattr(agent, "waypoint_done_flag", False):  # trained without --waypoint-done-flag: entry 103 was 0
        from cocarry.waypoint import DONE_INDEX
        f[DONE_INDEX] = 0.0
    return f


def _fast_act(agent, row) -> np.ndarray:
    """Exactly sb3_stranger_eval.Agent.act(row) (model.predict(deterministic=True) on agent._in(row)) for a
    feed-forward, deterministic partner, without predict's per-call overhead: the eval-mode switch (a walk over
    every torch module; the frozen partner is put in eval mode once, and again only if something switched it
    back) and the input checks. Same tensor, same forward (policy._predict), same clip, same output."""
    if agent.model is not agent._fast_model:  # model swapped after install (tests stub predict): SB3's path
        return type(agent).act(agent, row)
    policy = agent.model.policy
    x = agent._in(row)
    if not (isinstance(x, np.ndarray) and x.shape == policy.observation_space.shape):
        return agent._out(agent.model.predict(x, deterministic=True)[0])  # anything unusual: SB3's own path
    if policy.training:
        policy.set_training_mode(False)
    obs = th.as_tensor(np.array(x).reshape((-1, *policy.observation_space.shape)), device=agent._fast_device)
    with th.no_grad():
        actions = policy._predict(obs, deterministic=True)
    actions = actions.cpu().numpy().reshape((-1, *policy.action_space.shape))
    if policy.squash_output:
        actions = policy.unscale_action(actions)
    else:
        actions = np.clip(actions, policy.action_space.low, policy.action_space.high)
    return agent._out(actions.squeeze(axis=0))


def _use_fast_act(agent) -> None:
    """Give one partner copy the _fast_act path when it is exact (feed-forward, deterministic, Box input and
    action); others keep Agent.act."""
    from sb3_stranger_eval import Agent

    if type(agent) is not Agent or getattr(agent, "model", None) is None:
        return
    policy = agent.model.policy
    if (agent.recurrent or agent.stochastic or not isinstance(policy.observation_space, gym.spaces.Box)
            or not isinstance(policy.action_space, gym.spaces.Box) or len(policy.observation_space.shape) != 1):
        return
    policy.set_training_mode(False)
    agent._fast_device, agent._fast_model = policy.device, agent.model
    agent.act = types.MethodType(_fast_act, agent)


def check_partner_waypoint(name, agent, waypoint_on: bool, hidden: bool, done_flag: bool) -> None:
    """Refuse (ValueError) a frozen partner whose waypoint inputs the lane cannot give: one that reads a visible
    waypoint (slot 6) on a lane with the waypoint off or hidden (it would read "no spot" on every trip, even in
    case same), or one that reads the done flag (entry 103) on a lane without --waypoint-done-flag. Partners
    trained without the waypoint (or with it hidden) read slot 6 as 0 and fit any lane."""
    if getattr(agent, "waypoint", False) and not (waypoint_on and not hidden):
        raise ValueError(f"partner {name} reads the private waypoint (slot 6); this run's lane "
                         f"{'hides it (--waypoint-hidden)' if waypoint_on else 'has no waypoint (--waypoint-bonus)'}")
    if getattr(agent, "waypoint_done_flag", False) and not (waypoint_on and not hidden and done_flag):
        raise ValueError(f"partner {name} reads the waypoint done flag (entry 103); this run's lane does not write it "
                         "(train with --waypoint-done-flag)")


class PoolLaneEnv(gym.Env):
    """One physics lane (a PairEnv) seen as ONE learner environment next to a frozen partner (module docstring)."""

    def __init__(self, pair, seed, names, agents, block=1, mirror_p=MIRROR_P):
        if block < 1:
            raise ValueError("block must be >= 1")
        if not agents or len(names) != len(agents):
            raise ValueError("need one name per partner and at least one partner")
        for n, a in zip(names, agents):
            if getattr(a, "action_hold", 1) != pair.action_hold:
                raise ValueError(f"partner {n} was trained with --action-hold {a.action_hold}, "
                                 f"this run uses {pair.action_hold}")
            check_partner_waypoint(n, a, getattr(pair, "waypoint_on", False), getattr(pair, "wp_hidden", False),
                                   getattr(pair, "wp_done_flag", False))
        self.pair, self.block, self.mirror_p, self.names = pair, int(block), float(mirror_p), list(names)
        # per partner: [as-is, mirrored] copies sharing the loaded model and normalizer
        self.agents = []
        for a in agents:
            plain, mirrored = copy.copy(a), copy.copy(a)
            plain.mirror, mirrored.mirror = False, True
            for c in (plain, mirrored):
                _use_fast_act(c)
            self.agents.append((plain, mirrored))
        self.rng = np.random.default_rng(np.random.SeedSequence([seed, PARTNER_STREAM]))
        dim = pair.observation_space.shape[1]
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (dim,), np.float32)
        self.action_space = gym.spaces.Box(-1.0, 1.0, (3,), np.float32)
        self.learner, self.partner_idx, self.mirror, self.carry = 0, 0, False, 0
        self._pair_obs, self.seat = None, None

    @property
    def partner(self):
        return self.agents[self.partner_idx][int(self.mirror)]

    def _new_block(self):
        self.learner = int(self.rng.integers(2))
        self.partner_idx = int(self.rng.integers(len(self.agents)))
        self.mirror = bool(self.rng.random() < self.mirror_p)
        self.carry = 0

    def _start_carry(self):
        from sb3_stranger_eval import Seat

        self._pair_obs, _ = self.pair.reset()
        # every partner was checked against the lane up front (check_partner_waypoint): a visible-waypoint reader
        # only on a lane that shows the waypoint
        self.seat = Seat(self.partner, waypoint_ok=getattr(self.pair, "waypoint_on", False)
                         and not getattr(self.pair, "wp_hidden", False))  # fresh history (first frame repeated) and memory, as each eval episode
        self.carry += 1
        return np.array(self._pair_obs[self.learner], np.float32, copy=True)

    def reset(self, *, seed=None, options=None):
        self._new_block()
        return self._start_carry(), {}

    def partner_input(self) -> np.ndarray:
        """The partner's newest frame with its own inputs, from ITS row of the current lane observation."""
        end = 1 - self.learner
        row = np.asarray(self._pair_obs[end], np.float32)
        body = row.size - row.size % FRAME_SIZE  # a learner --time-obs column is not a frame
        newest = row[body - FRAME_SIZE:body]
        la = None
        if self.partner.lookahead:
            env = self.pair.lane.env
            post = env.obstacles[2]
            la = op.lookahead_slot(env.telemetry(), post.center, post.radius)[end]
        return partner_frame(self.partner, newest, la)

    def partner_action(self) -> np.ndarray:
        from sb3_stranger_eval import time_left

        return np.asarray(self.seat.act(self.partner_input(), time_left(self.pair)), np.float32)

    def step(self, action):
        acts = np.zeros((2, 3), np.float32)
        acts[self.learner] = np.asarray(action, np.float32).reshape(3)
        acts[1 - self.learner] = self.partner_action()
        obs, reward, term, trunc, info = self.pair.step(acts)
        if "end_bonus" in info:  # private per-end reward (PairEnv.end_bonus_fn): only the learner's share
            reward = reward + float(info["end_bonus"][self.learner])
            info = {k: v for k, v in info.items() if k != "end_bonus"}
        if not (term or trunc):
            self._pair_obs = obs
            return np.array(obs[self.learner], np.float32, copy=True), reward, False, False, {}
        info = {**info, "partner": self.names[self.partner_idx], "partner_idx": self.partner_idx,
                "mirror": int(self.mirror), "learner_end": self.learner, "carry": self.carry}
        if self.carry >= self.block:  # a real episode end: success/failure terminated, timeout truncated
            return np.array(obs[self.learner], np.float32, copy=True), reward, term, trunc, info
        return self._start_carry(), reward, False, False, info  # interior carry end: hidden from PPO

    def close(self):
        self.pair.close()


def make_lane(make_pair, seed, items, block):
    """Training factory (runs inside the env worker, or in process): the lane's PairEnv from make_pair() and
    its own copies of the partners."""
    import multiprocessing

    import torch

    if multiprocessing.parent_process() is not None:  # a SubprocVecEnv worker: partner forward passes on 1 thread
        torch.set_num_threads(1)
    names, agents = load_partners(items)
    return PoolLaneEnv(make_pair(), seed, names, agents, block=block)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check_args(args) -> None:
    """--partner / --partner-specs / --block combinations; raises SystemExit with a plain message."""
    if args.partner != "pool":
        if args.partner_specs:
            raise SystemExit("--partner-specs needs --partner pool")
        if args.block != 1:
            raise SystemExit("--block needs --partner pool")
        return
    if not args.partner_specs:
        raise SystemExit("--partner pool needs --partner-specs SPEC [SPEC ...]")
    if args.block < 1:
        raise SystemExit("--block must be >= 1")
    if args.task != "onepost":
        raise SystemExit("--partner pool is One-Post only (--task onepost)")
    if args.both_informed_frac != 1.0:
        raise SystemExit("--partner pool: both ends are told the goal (the partners were); drop --both-informed-frac")
    bad = [flag for flag, on in (("--recurrent", args.recurrent), ("--no-post", args.no_post),
                                 ("--post-range", args.post_range is not None),
                                 ("--side-told", args.side_told is not None), ("--mirror-aug", args.mirror_aug),
                                 ("--post-ladder", args.post_ladder),
                                 ("--refit-post-obs", args.refit_post_obs is not None),
                                 ("--blank-parked", args.blank_parked)) if on]
    if bad:
        raise SystemExit(f"--partner pool cannot be combined with {', '.join(bad)}")
    for s in args.partner_specs:
        check_spec(s)


def prepare(args, out: Path) -> list[str]:
    """Main process, before any worker starts: load every partner once (refuses unreadable or mismatched ones)
    and write OUT/pool_partners.json (names, specs, file hashes, input flags). Returns the names."""
    names, agents = load_partners(args.partner_specs)
    rows = []
    for item, name, a in zip(args.partner_specs, names, agents):
        if a.action_hold != args.action_hold:
            raise SystemExit(f"partner {name} was trained with --action-hold {a.action_hold}; "
                             f"this run uses {args.action_hold}")
        try:  # the same check every lane repeats (PoolLaneEnv), here before any worker starts
            check_partner_waypoint(name, a, getattr(args, "waypoint_bonus", None) is not None,
                                   bool(getattr(args, "waypoint_hidden", False)),
                                   bool(getattr(args, "waypoint_done_flag", False)))
        except ValueError as e:
            raise SystemExit(str(e)) from None
        spec = parse_spec(item)[1]
        zip_, pkl = spec_files(spec)
        rows.append({"name": name, "spec": spec, "model_sha256": _sha256(zip_), "vecnormalize_sha256": _sha256(pkl),
                     "post_goal_frame": bool(a.post_goal_frame), "lookahead": bool(a.lookahead),
                     "time_obs": bool(a.time_obs), "frame_history": int(a.frame_history),
                     "recurrent": bool(a.recurrent), "post_range": a.post_range,
                     "blank_parked": bool(a.blank_parked)})
    (out / "pool_partners.json").write_text(json.dumps({
        "partner_specs": list(args.partner_specs), "partners": rows, "block": args.block, "mirror_p": MIRROR_P,
        "deterministic_partners": True, "side_input": 0.0, "stream": PARTNER_STREAM}, indent=1) + "\n")
    print("partner pool: " + ", ".join(f"{r['name']}{' (pgf)' if r['post_goal_frame'] else ''}"
                                       f"{' (lookahead)' if r['lookahead'] else ''}" for r in rows)
          + f"; block {args.block}; half mirrored; all {args.lanes} lanes pool lanes", flush=True)
    return names
