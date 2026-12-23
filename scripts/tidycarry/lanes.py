"""The lanes of train_ppo.py: one lane = one env = two SB3 environments (one with a partner),
its partners (frozen pool partners, scripted partners) and the two vec envs that run lanes in
worker processes (`--vec-env pipe` here, `--vec-env fast` in fast_vec.py)."""

from __future__ import annotations

import argparse
import copy
import dataclasses
import json
import math
import multiprocessing as mp
from collections import deque
from pathlib import Path

import critic_lane
import numpy as np
import teacher
from pool_edit import PoolEdit
from reader import make_reader, mirror_policy_obs
from reward import Axial, Brake, ClearTrue, GoalDamp, Rest, Reward, clearance_potential
from sampling import make_sampler
from scenes import (
    exam_like,
    make_scene,
    make_scene_steps,
    normalized,
    parse_scenes,
    task_of,
    train_params,
)
from sight import make_sight
from twins import make_twins

from who_leads.envs.tidycarry.env import TidyCarryEnv
from who_leads.envs.tidycarry.mirror import ACTION_SIGN, mirror_action, mirror_obs
from who_leads.envs.tidycarry.partners import STYLES, Scripted
from who_leads.envs.tidycarry.scene import TEST_SEED_BASE, Scene


def use_native(env: TidyCarryEnv, mode: str) -> bool:
    """--native-step: switch `env` to the C substep loop (env.use_native; the same numbers).
    mode "auto": keep the Python loop when the library cannot be built or fails its checks;
    "require": raise then. Returns whether the C loop is on."""
    from who_leads.envs.tidycarry.native import NativeUnavailable

    try:
        env.use_native()
        return True
    except NativeUnavailable:
        if mode == "require":
            raise
        return False


def _obs(env: TidyCarryEnv, obs: np.ndarray) -> np.ndarray:
    meta = env.scene.meta
    if meta and "time_scale_s" in meta:  # goal-approach (scenes.py): a long trip's last seconds
        left = (env.scene.time_limit_s - env.time) / meta["time_scale_s"]
    else:
        left = 1.0 - env.time / env.scene.time_limit_s
    if type(obs) is not np.ndarray or obs.dtype != np.float32 or obs.ndim != 2 \
            or obs.shape[0] != 2:
        return np.concatenate((obs, np.full((2, 1), left, np.float32)), axis=1)
    out = np.empty((2, obs.shape[1] + 1), np.float32)  # the concatenation, in place
    out[:, :-1] = obs
    out[:, -1] = left  # rounded to float32 as np.full did
    hint = getattr(env, "route_hint", None)  # --route-hint (t148-next): own route, goal channels
    return out if hint is None else hint.apply(env, out)


def set_route_hint(env: TidyCarryEnv, scene, ahead: float) -> None:
    """--route-hint D: from this trip on each robot's goal channels show the point D metres ahead
    on a route it plans itself from the obstacles it has had in its own view (next_ref.RouteHint).
    0 = off (the attribute is cleared)."""
    if ahead <= 0:
        env.route_hint = None
        return
    from next_ref import RouteHint  # here: next_ref imports train_ppo, which imports this module

    env.route_hint = RouteHint(scene, env.params, ahead, env.params.obstacle_range,
                               (0.25, 0.1))


try:  # the ufunc np.clip calls for float arrays with both bounds (numpy._core._methods._clip)
    from numpy._core.umath import clip as _clip
except ImportError:  # pragma: no cover (numpy < 2)
    _clip = np.clip

PARTNER_FRAME = np.array((-1.0, -1.0, 1.0), np.float32)  # partner's bar frame -> mine (x, y flip)


def partner_in_my_frame(partner_act: np.ndarray, mirrored: bool = False) -> np.ndarray:
    """The partner's executed (forward, left, turn) seen in my bar frame (x toward the partner):
    both frames share the bar, the partner's x and y point the other way, the turn is the same.
    Through the mirror (my seat mirrored) left and turn also flip."""
    v = np.clip(partner_act, -1.0, 1.0) * PARTNER_FRAME
    return v * ACTION_SIGN if mirrored else v


def run_cfg(model_path: str | Path) -> dict | None:
    """The training config (cmd.txt) of the run a model file belongs to, or None."""
    p = Path(model_path)
    cmd = (p.parent.parent if p.parent.name == "checkpoints" else p.parent) / "cmd.txt"
    return json.loads(cmd.read_text().split("\n", 1)[1]) if cmd.exists() else None


def load_partner(path: str):
    import pickle

    from stable_baselines3 import PPO

    p = Path(path)
    vn = p.with_name(p.name.replace("model_", "vecnormalize_")).with_suffix(".pkl") \
        if p.name.startswith("model_") else p.with_name("vecnormalize.pkl")
    with open(vn, "rb") as f:
        norm = pickle.load(f)
    norm.training = False
    return PPO.load(str(p), device="cpu"), norm, make_reader(run_cfg(p) or {})


def pool_spec(a) -> list[tuple[str, str]]:
    return [tuple(x.split("=", 1)) for x in a.pool.split(",")] if a.pool else []


ROUTE = "route"  # the scripted partner that plans the way (route_partner.py)


def scripted_spec(a) -> list[tuple[str, float]]:
    out = []
    for part in a.scripted.split(",") if a.scripted else []:
        style, _, w = part.partition(":")
        if style not in STYLES and style != ROUTE:
            raise SystemExit(f"--scripted: unknown style {style!r} "
                             f"(styles: {(*STYLES, ROUTE)})")
        if style == ROUTE and getattr(a, "critic_lane", False):
            raise SystemExit("--critic-lane has no input for the scripted style route")
        try:
            weight = float(w or 1)
        except ValueError:
            raise SystemExit(f"--scripted: weight of {style!r} is not a number: {w!r}") from None
        if not (math.isfinite(weight) and weight > 0):
            raise SystemExit(f"--scripted: weight of {style!r} must be finite and > 0, got {w!r}")
        out.append((style, weight))
    if out:
        normalized([w for _, w in out], "--scripted")
    return out


def lane_kind(a, lane: int) -> str:
    """'pool' for the first --pool-lanes lanes (with --pool), 'scripted' for the next
    --scripted-lanes (with --scripted), else 'self'."""
    k_pool = min(a.pool_lanes, a.lanes) if a.pool else 0
    k_script = a.scripted_lanes if a.scripted else 0
    if lane < k_pool:
        return "pool"
    return "scripted" if lane < k_pool + k_script else "self"


def transitions_per_step(a) -> int:
    """PPO transitions per vec step: 2 per self-play lane, 1 per partner lane (one learner seat)."""
    return sum(1 if lane_kind(a, lane) != "self" else 2 for lane in range(a.lanes))


class FrozenPartner:
    """A frozen pool partner's action for one observation row: the numbers of
    `model.predict(norm.normalize_obs(row), deterministic=True)` (SB3), computed with the policy's
    own layers. Only for the exact layer types train_ppo builds (MlpPolicy or GuessPolicy, a plain
    flatten feature extractor over a flat Box, a diagonal Gaussian action, no squashing), and only
    if it also matches `predict` on sample rows; any other policy keeps using `predict`."""

    def __init__(self, model, norm):
        import torch

        self.torch, self.model, self.norm = torch, model, norm
        pol = model.policy
        self.direct = False
        try:
            if not self.known_layout(pol):
                return
            self.actor, self.head = pol.mlp_extractor.policy_net, pol.action_net
            self.low, self.high = pol.action_space.low, pol.action_space.high
            self.mean, self.clip = norm.obs_rms.mean, norm.clip_obs
            self.scale = np.sqrt(norm.obs_rms.var + norm.epsilon)
            rng = np.random.default_rng(0)
            rows = self.mean + rng.normal(size=(8, len(self.mean))) * np.sqrt(norm.obs_rms.var)
            rows = np.concatenate((rows, np.zeros((1, len(self.mean))))).astype(np.float32)
            pol.set_training_mode(False)
            self.direct = bool(norm.norm_obs) and all(
                np.array_equal(self._direct(r[None]), self._predict(r[None])) for r in rows)
        except Exception:  # an unusual policy: keep SB3's own path
            self.direct = False

    @staticmethod
    def known_layout(pol) -> bool:
        """True only for the exact policy structure `_direct` reproduces: obs -> flatten (no-op on a
        flat Box) -> actor MLP -> action_net -> clip. Subclasses or custom extractors are refused
        by type, not by sampling, since a sample cannot prove equality on every input."""
        import gymnasium as gym
        from stable_baselines3.common.distributions import DiagGaussianDistribution
        from stable_baselines3.common.policies import ActorCriticPolicy
        from stable_baselines3.common.torch_layers import FlattenExtractor

        from who_leads.envs.tidycarry.guess import GuessPolicy

        extractors = {pol.features_extractor, getattr(pol, "pi_features_extractor", None)}
        return (type(pol) in (ActorCriticPolicy, GuessPolicy)
                and all(type(e) is FlattenExtractor for e in extractors)
                and type(pol.action_dist) is DiagGaussianDistribution
                and not pol.squash_output
                and isinstance(pol.observation_space, gym.spaces.Box)
                and len(pol.observation_space.shape) == 1
                and isinstance(pol.action_space, gym.spaces.Box))

    def _predict(self, row: np.ndarray) -> np.ndarray:
        return self.model.predict(self.norm.normalize_obs(row), deterministic=True)[0]

    def _direct(self, row: np.ndarray) -> np.ndarray:
        x = np.clip((row - self.mean) / self.scale, -self.clip, self.clip).astype(np.float32)
        with self.torch.no_grad():
            out = self.head(self.actor(self.torch.as_tensor(x))).numpy()
        return np.clip(out, self.low, self.high)

    def act(self, row: np.ndarray) -> np.ndarray:
        """row: (1, inputs) float32, the partner's own view. Returns (1, 3) float32."""
        return self._direct(row) if self.direct else self._predict(row)


def load_pool(a) -> list[tuple]:
    """(name, FrozenPartner, Reader config) of every --pool partner, loaded once per worker."""
    out = []
    for name, path in pool_spec(a):
        model, norm, _ = load_partner(path)
        out.append((name, FrozenPartner(model, norm), run_cfg(path) or {}))
    return out


def _scripted(style: str) -> Scripted:
    if style != ROUTE:
        return Scripted(style)
    from route_partner import RoutePartner  # only a run that uses it loads it

    return RoutePartner()


def lane_partners(a, lane: int, pool: list[tuple] | None):
    """A lane's partners: its own state (a pool partner's Reader, a scripted partner's
    personality) on the worker's shared models."""
    kind = lane_kind(a, lane)
    if kind == "pool":
        return [(name, actor, make_reader(cfg)) for name, actor, cfg in pool]
    if kind == "scripted":
        return [(f"s:{style}", _scripted(style), w) for style, w in scripted_spec(a)]
    return None


class Lane:
    """One lane: one env, its scene and partner draws, the learner's Reader, the reward and the
    guess targets. The one place where a lane's trips are defined: both vec envs drive it (the
    pipe worker `_worker_body` and the fast workers of fast_vec.py), so a change here changes
    both. `reset()` returns the learner's first observations; `step(actions)` returns (obs,
    reward, terminated, truncated, trip record, final obs, guess targets).

    partners: None (self-play, two learner seats), [(name, FrozenPartner, Reader | None), ...]
    (a pool lane) or [(name, Scripted, weight), ...] (a scripted lane); `lane_partners` builds
    them. ahead: trips to look ahead for scenes worth building early (`_plan`, `prefetch`); it
    never changes what a trip is.

    The order of every random draw and env call is the one of the worker loop before the speed
    work (commit fdd3e59); tests/test_tidycarry_speed.py keeps that loop and compares every
    number."""

    def __init__(self, a, lane: int, partners=None, ahead: int = 0):
        self.a, self.lane, self.partners, self.ahead = a, lane, partners, ahead
        self.params = train_params(a)
        kinds, probs = parse_scenes(a.scenes)
        self.p_start = None
        if a.ramp_from:
            k0, p0 = parse_scenes(a.ramp_from)
            kinds = list(dict.fromkeys(kinds + k0))
            p_end = np.zeros(len(kinds))
            for k, w in zip(*parse_scenes(a.scenes), strict=True):
                p_end[kinds.index(k)] += w
            self.p_start = np.zeros(len(kinds))
            for k, w in zip(k0, p0, strict=True):
                self.p_start[kinds.index(k)] += w
            probs = p_end
        self.kinds, self.probs = kinds, probs
        self.decisions = 0
        self.rng = np.random.default_rng([a.seed, lane])
        self.env = TidyCarryEnv(kinds[0], self.params)
        if getattr(a, "native_step", "off") != "off":  # --native-step: the substep loop in C
            use_native(self.env, a.native_step)
        self.reader = make_reader(a)
        self.reward = Reward(a)
        self.radius = self.params.success_radius
        # --r-rest (reward.Rest): None when off, so a run without it computes what it did before
        self.rest = Rest(a, self.params) if getattr(a, "r_rest", 0.0) else None
        # --r-clear-true (reward.ClearTrue): None when off, likewise
        self.clear = ClearTrue(a, self.params) if getattr(a, "r_clear_true", 0.0) else None
        # --r-axial (reward.Axial) and --r-goal-damp (reward.GoalDamp): None when off, likewise
        self.axial = Axial(a, self.params) if getattr(a, "r_axial", 0.0) else None
        self.damp = GoalDamp(a) if getattr(a, "r_goal_damp", 0.0) else None
        # --r-brake (reward.Brake): None when off, likewise
        self.brake = Brake(a, self.params) if getattr(a, "r_brake", 0.0) else None
        self.seats_total = transitions_per_step(a)
        self.prng = np.random.default_rng([a.seed, lane, 77])
        self.seat, self.partner, self.mirrored = 0, None, False
        self.flip = None  # self-play: the seat that plays this trip through the mirror
        self.self_mirror = getattr(a, "self_mirror", 0.0)
        self.scripted = bool(partners) and isinstance(partners[0][1], Scripted)
        self.weights = (normalized([p[2] for p in partners], "--scripted")
                        if self.scripted else None)
        self.sampler = make_sampler(a, lane, partners, self.weights)  # --partner-sampling
        self.partner_i = 0
        self.sight = make_sight(a, lane, self.params.obstacle_range)  # --sight-ranges
        # --route-margin (scenes.make_scene): None when off, so the scenes are those of before
        self.route_margin = getattr(a, "route_margin", 0.0) or None
        # --prefetch-models: the MuJoCo models of coming trips, built ahead ((kind, seed) -> the
        # result of env.prebuild); empty when off, so reset builds its model as before
        self.prebuild = bool(getattr(a, "prefetch_models", False))
        self.models: dict = {}
        # --pool-goal-shift / --pool-post-shift (pool_edit.py): pool lanes only, None when off
        self.edit = (PoolEdit(a, lane, self.params)
                     if partners and not self.scripted and (getattr(a, "pool_goal_shift", "")
                                                            or getattr(a, "pool_post_shift", ""))
                     else None)
        self.critic = critic_lane.on(a)  # --critic-lane: privileged columns after each row
        self.teach = teacher.stage(a) is not None
        self.twins = make_twins(a, lane, self.params)  # --sight-twins (self-play lanes)
        self.twin_ranges = None
        self.jobs: dict = {}  # (kind, seed) -> the scene of a coming trip, or its unfinished build
        self.misses = 0  # trips whose scene was not ready (built on the spot)
        self._begin()

    # -- trips ------------------------------------------------------------------------------------

    def steps_done(self) -> int:  # PPO transitions so far (lanes step in lockstep)
        return self.decisions * self.seats_total

    def _set_noise(self) -> None:  # wrist noise 0 -> the run's value over the first N transitions
        a = self.a
        if a.noise_ramp:
            frac = min(1.0, self.steps_done() / a.noise_ramp)
            self.env.params = dataclasses.replace(
                self.env.params if self.sight or self.twins else self.params,  # keep the ranges
                wrist_noise_force=frac * self.params.wrist_noise_force,
                wrist_noise_moment=frac * self.params.wrist_noise_moment)

    def _draw(self, rng: np.random.Generator) -> tuple[str, int]:
        """One trip's scene kind and seed from `rng`, with the mix of kinds as it is now."""
        p = self.probs
        if self.p_start is not None:
            frac = min(1.0, self.steps_done() / max(1, self.a.ramp_steps))
            p = (1 - frac) * self.p_start + frac * self.probs
        kind = self.kinds[rng.choice(len(self.kinds), p=p / p.sum())]
        return kind, int(rng.integers(0, TEST_SEED_BASE))

    def _scene(self, kind: str, seed: int) -> Scene:
        job = self.jobs.get((kind, seed))
        if isinstance(job, Scene):
            return job
        self.misses += exam_like(kind) or self.route_margin is not None
        if job is None:
            return make_scene(kind, seed, self.params, route_margin=self.route_margin)
        while True:  # started but not finished: finish it now
            try:
                next(job)
            except StopIteration as done:
                return done.value

    def _plan(self) -> None:
        """Look `ahead` trips ahead on a copy of the scene stream and queue the scenes worth
        building early (the kinds with a route check; every kind with --route-margin or
        --prefetch-models)."""
        if not self.ahead:
            return
        peek, want = copy.deepcopy(self.rng), {}
        every = self.route_margin is not None or self.prebuild
        for _ in range(self.ahead):
            key = self._draw(peek)
            if (every or exam_like(key[0])) and key not in want:
                want[key] = self.jobs.get(key) or make_scene_steps(*key, self.params,
                                                                   self.route_margin)
        self.jobs = want
        if self.models:
            self.models = {k: v for k, v in self.models.items() if k in want}

    def prefetch(self, depth: int, heavy: bool = False) -> bool:
        """Do one slice of work on the scene `depth` trips ahead; False if it needs none.
        `heavy`: a long slice is welcome now (a pause): with --prefetch-models, a scene that is
        ready gets its MuJoCo model built (about 1 ms, in one piece)."""
        if depth >= len(self.jobs):
            return False
        key = list(self.jobs)[depth]
        job = self.jobs[key]
        if isinstance(job, Scene):
            if heavy and self.prebuild and key not in self.models and not (
                    depth == 0 and (job.arena, job.walls, job.obstacles) == self.env._model_key):
                self.models[key] = self.env.prebuild(job)
                return True
            return False
        try:
            next(job)
        except StopIteration as done:
            self.jobs[key] = done.value
        return True

    def _new_episode(self):
        kind, seed = self._draw(self.rng)
        env = self.env
        twin = self.twins.draw() if self.twins else None  # --sight-twins: replaces the scene
        self.twin_ranges = twin[2] if twin else None
        env.task = task_of(kind) if twin is None else "T1"
        self._set_noise()
        if twin is None:
            scene = self._scene(kind, seed)
            built = self.models.pop((kind, seed), None) if self.models else None
            obs, info = env.reset(scene=scene, built=built) if built else env.reset(scene=scene)
        else:  # the drawn trip's prefetched scene and model go unused (_plan drops them)
            kind = twin[0]
            obs, info = env.reset(scene=twin[1])
        if getattr(self.a, "route_hint", 0.0) > 0:
            set_route_hint(env, env.scene, self.a.route_hint)
        self._plan()
        if self.reader:
            self.reader.reset()
        for p in self.partners or ():
            if not self.scripted and p[2] is not None:  # a pool partner's own Reader
                p[2].reset()
        return _obs(env, obs), info["goal_distance"], kind

    def _pick(self) -> None:  # after _new_episode(): a scripted partner draws from the scene
        prng, partners = self.prng, self.partners
        if not partners:
            self.flip = (int(prng.integers(2))
                         if self.self_mirror and prng.random() < self.self_mirror else None)
            return
        self.seat = int(prng.integers(2))
        if self.scripted:
            self.partner_i = int(prng.choice(len(partners), p=self.weights))
            if self.sampler:  # the draw above is made and discarded (sampling.py)
                self.partner_i = self.sampler.draw()
            self.partner = partners[self.partner_i]
            self.partner[1].reset(self.env, 1 - self.seat, prng)
            self.mirrored = False
        else:
            self.partner_i = int(prng.integers(len(partners)))
            if self.sampler:
                self.partner_i = self.sampler.draw()
            self.partner = partners[self.partner_i]
            self.mirrored = bool(self.a.pool_mirror) and bool(prng.random() < self.a.pool_mirror)
            if self.edit is not None:  # its own stream: every other draw is as without it
                self.edit.draw(self.env.scene)

    def _begin(self) -> np.ndarray:
        obs, self.dist, self.kind = self._new_episode()
        self._pick()
        if self.sight:  # this trip's ranges per seat; the first observation seen with them
            self.env.params = dataclasses.replace(self.env.params,
                                                  obstacle_range=self.sight.draw(self))
            obs = _obs(self.env, self.env.observe())
        if self.twins:  # a twin trip's (seeing, blind) ranges, else the run's range
            self.env.params = dataclasses.replace(
                self.env.params, obstacle_range=self.twin_ranges or self.params.obstacle_range)
            obs = _obs(self.env, self.env.observe())
        if self.rest is not None:
            self.rest.reset()
        if self.clear is not None:
            self.clear.reset(self.env)
        if self.axial is not None:
            self.axial.reset()
        if self.damp is not None:
            self.damp.reset()
        if self.brake is not None:
            self.brake.reset(self.env)
        self.pobs = obs
        self.phi = clearance_potential(self.env, self.a.r_clear, self.a.clear_dist)
        return obs

    def _trip_name(self) -> str:
        if self.partners:
            return f"{self.kind}@{self.partner[0]}{'~m' if self.mirrored else ''}"
        return f"{self.kind}~m" if self.flip is not None else self.kind

    def _mine(self, o: np.ndarray) -> np.ndarray:
        o = np.array(self.reader.obs(o) if self.reader else o, np.float32)
        if self.partners:
            return self._priv(o[self.seat:self.seat + 1])
        if self.flip is not None:
            o[self.flip] = mirror_policy_obs(o[self.flip])
        return self._priv(o)

    def _priv(self, o: np.ndarray) -> np.ndarray:  # --critic-lane: the critic's extra columns
        if self.teach:  # --teacher-input / --teacher (C2): partner state (and trip time)
            o = np.concatenate((o, teacher.lane_columns(self)), 1)
        return np.concatenate((o, critic_lane.privileged(self)), 1) if self.critic else o

    def _guess_targets(self, act: np.ndarray) -> np.ndarray:
        if self.partners:
            return partner_in_my_frame(act[1 - self.seat])[None]
        # row i = partner_in_my_frame(act[1 - i], flip == i), both rows at once (act: float32)
        v = _clip(act[::-1], -1.0, 1.0) * PARTNER_FRAME
        if self.flip is not None:
            v[self.flip] *= ACTION_SIGN
        return v

    # -- the two commands -------------------------------------------------------------------------

    def reset(self) -> np.ndarray:
        return self._mine(self._begin())

    def step(self, data: np.ndarray):
        a, env, partners, seat = self.a, self.env, self.partners, self.seat
        self.decisions += 1
        self._set_noise()
        if partners:
            if self.scripted:
                pa = self.partner[1].act(env)[None]
            else:
                _, actor, memory = self.partner
                po = self.pobs if self.edit is None else self.edit.edit(self.pobs, 1 - seat)
                po = mirror_obs(po) if self.mirrored else po  # the partner's view
                po = memory.obs(po) if memory else po
                pa = actor.act(po[1 - seat:2 - seat])
                pa = mirror_action(pa) if self.mirrored else pa
            act = np.zeros((2, 3), np.float32)
            act[seat], act[1 - seat] = data[0], pa[0]
            data = act
        else:
            data = np.array(data, np.float32).reshape(2, 3)
            if self.flip is not None:  # that seat chose its action in the mirrored world
                data[self.flip] = mirror_action(data[self.flip])
        o, _, term, trunc, info = env.step(data)
        guess = self._guess_targets(data)
        if self.reader:
            self.reader.push(o, data)
        if partners and not self.scripted and self.partner[2] is not None:  # in its own frame
            v = mirror_obs(o) if self.mirrored else o
            self.partner[2].push(
                v, np.stack([mirror_action(x) for x in data]) if self.mirrored else data)
        if a.timeout_terminal and trunc:
            term, trunc = True, False
        scale = min(1.0, self.steps_done() / a.penalty_ramp) if a.penalty_ramp else 1.0
        r = self.reward(self.dist, info, self.radius, scale)
        if a.r_clear:
            phi2 = 0.0 if term else clearance_potential(env, a.r_clear, a.clear_dist)
            r += a.gamma * phi2 - self.phi
            self.phi = phi2
        if self.rest is not None:
            r += self.rest(info, self.radius)
        if self.axial is not None:
            r += self.axial(env, info, scale)
        if self.damp is not None:
            r += self.damp(info, scale)
        if self.brake is not None:
            r += self.brake(env, info["events"])
        if self.clear is not None:
            r += self.clear(env)
            self.clear.trip_reward += r
        self.dist = info["goal_distance"]
        o = _obs(env, o)
        if term or trunc:
            ep = {"outcome": info["outcome"], "clean": bool(info["clean"]),
                  "kind": self._trip_name(),
                  "time": info["time"], "bump_decisions": info["bump_decisions"]}
            if self.sampler:  # before _begin() draws the next partner
                self.sampler.update(self.partner_i, info["outcome"] == "success")
                ep["sampling"] = self.sampler.state()
            if self.sight:
                ep["sight"] = self.sight.record(self)
            if self.edit is not None:
                ep.update(self.edit.record())
            if self.twins and self.twins.trip is not None:
                ep["twin"] = dict(self.twins.trip)
            if self.rest is not None:
                ep["rest"] = self.rest.total  # this trip's --r-rest pay (outcomes rows sum it)
            if self.axial is not None:
                ep["axial"] = self.axial.total  # this trip's --r-axial cost (<= 0)
            if self.damp is not None:
                ep["goal_damp"] = self.damp.total  # this trip's --r-goal-damp cost (<= 0)
            if self.clear is not None:  # --r-clear-true: its cost, the closest pass, all reward
                ep["clear_true"] = self.clear.total
                ep["clear_min"] = self.clear.min
                ep["trip_reward"] = self.clear.trip_reward
            if self.brake is not None:  # --r-brake: its cost, the worst excess, contact speed
                ep["brake"] = self.brake.total
                ep["brake_excess_max"] = self.brake.excess_max
                ep["contact_speed"] = self.brake.contact_speed
            final = self._mine(o)
            return self._mine(self._begin()), r, term, trunc, ep, final, guess
        self.pobs = o
        return self._mine(o), r, False, False, None, None, guess


def _worker(conn, lane: int, args_dict: dict) -> None:
    a = argparse.Namespace(**args_dict)
    pool = None
    if lane_kind(a, lane) == "pool":
        import torch

        torch.set_num_threads(1)
        pool = load_pool(a)
    _worker_body(conn, lane, a, lane_partners(a, lane, pool))


def _worker_body(conn, lane: int, a, partners=None) -> None:
    """One lane behind a pipe (`--vec-env pipe`): answer "step" and "reset" from its Lane."""
    ln = Lane(a, lane, partners)
    while True:
        cmd, data = conn.recv()
        if cmd == "step":
            conn.send(ln.step(data))
        elif cmd == "reset":
            conn.send(ln.reset())
        elif cmd == "close":
            conn.close()
            return


def make_vec_env(args):
    import gymnasium as gym
    from stable_baselines3.common.vec_env.base_vec_env import VecEnv

    class LaneVecEnv(VecEnv):
        def __init__(self, n_lanes: int):
            ctx = mp.get_context("fork")
            self.conns, self.procs = [], []
            for lane in range(n_lanes):
                parent, child = ctx.Pipe()
                p = ctx.Process(target=_worker, args=(child, lane, vars(args)), daemon=True)
                p.start()
                child.close()
                self.conns.append(parent)
                self.procs.append(p)
            self.n_lanes = n_lanes
            self.seats = [1 if lane_kind(args, lane) != "self" else 2 for lane in range(n_lanes)]
            obs_space = gym.spaces.Box(-np.inf, np.inf,
                                       (critic_lane.learner_obs_dim(args),), np.float32)
            act_space = gym.spaces.Box(-1.0, 1.0, (3,), np.float32)
            super().__init__(sum(self.seats), obs_space, act_space)
            self._actions = None
            self.episodes: list[dict] = []
            # the guess head's data: per vec step, each learner seat's partner action (own frame)
            # and whether the trip ended; one rollout's worth (guess.GuessPPO reads it)
            self.guess_log: deque = deque(maxlen=args.n_steps)

        def reset(self):
            for c in self.conns:
                c.send(("reset", None))
            return np.concatenate([c.recv() for c in self.conns])

        def step_async(self, actions):
            acts = np.asarray(actions).reshape(-1, 3)
            cut = np.cumsum([0] + self.seats)
            self._actions = [acts[cut[i]:cut[i + 1]] for i in range(self.n_lanes)]

        def step_wait(self):
            for c, act in zip(self.conns, self._actions, strict=True):
                c.send(("step", act))
            obs, rews, dones, infos, guess = [], [], [], [], []
            for c, n in zip(self.conns, self.seats, strict=True):
                o, r, term, trunc, ep, final, g = c.recv()
                obs.append(o)
                guess.append(g)
                rews += [r] * n
                dones += [term or trunc] * n
                for i in range(n):
                    info = {}
                    if ep is not None:
                        info["terminal_observation"] = final[i]
                        info["TimeLimit.truncated"] = bool(trunc and not term)
                        if i == 0:
                            info["episode_outcome"] = ep
                            self.episodes.append(ep)
                    infos.append(info)
            self.guess_log.append((np.concatenate(guess), np.array(dones)))
            return (np.concatenate(obs), np.array(rews, np.float32), np.array(dones), infos)

        def close(self):
            for c in self.conns:
                try:
                    c.send(("close", None))
                except (BrokenPipeError, OSError):
                    pass
            for p in self.procs:
                p.join(timeout=5)

        def get_attr(self, name, indices=None):
            return [None] * len(self._get_indices(indices))

        def set_attr(self, name, value, indices=None):
            pass

        def env_method(self, name, *a, indices=None, **k):
            return [None] * len(self._get_indices(indices))

        def env_is_wrapped(self, wrapper_class, indices=None):
            return [False] * len(self._get_indices(indices))

    class FastVecEnv(VecEnv):
        """The fast lanes (fast_vec.py) as an SB3 vec env: the same data as LaneVecEnv."""

        def __init__(self):
            from fast_vec import FastLanes

            self.lanes = FastLanes(args, workers=args.workers, ahead=args.prefetch,
                                   spin_ms=args.spin_ms, pause_every=args.n_steps,
                                   pin=getattr(args, "pin_lanes", "off"))
            obs_space = gym.spaces.Box(-np.inf, np.inf,
                                       (critic_lane.learner_obs_dim(args),), np.float32)
            super().__init__(self.lanes.n_seats, obs_space,
                             gym.spaces.Box(-1.0, 1.0, (3,), np.float32))
            self._actions = None
            self.episodes = self.lanes.episodes
            self.guess_log: deque = deque(maxlen=args.n_steps)

        def reset(self):
            return self.lanes.reset()

        def step_async(self, actions):  # the lanes start at once (the actions are copied)
            self.lanes.send(actions)

        def step_wait(self):
            obs, rews, dones, infos, guess = self.lanes.finish()
            self.guess_log.append((guess, dones.copy()))
            return obs, rews, dones, infos

        def close(self):
            self.lanes.close()

        def get_attr(self, name, indices=None):
            return [None] * len(self._get_indices(indices))

        def set_attr(self, name, value, indices=None):
            pass

        def env_method(self, name, *a, indices=None, **k):
            return [None] * len(self._get_indices(indices))

        def env_is_wrapped(self, wrapper_class, indices=None):
            return [False] * len(self._get_indices(indices))

    if getattr(args, "vec_env", "fast") == "pipe":
        return LaneVecEnv(args.lanes)
    return FastVecEnv()
