"""The fast lanes of train_ppo.py: the same trips and the same numbers as its per-lane pipes
(`train_ppo._worker_body` + `LaneVecEnv`, kept as `--vec-env pipe` and as the reference the tests
compare with), several times more robot steps per second. Numbers: docs/unified-env/v3/SPEED.md.

What is different is only where the time goes:

- Workers hold several lanes each (`--workers`, default one per allowed core, less one for the
  trainer) and step them one after another, so one message per worker, not per lane, crosses
  between the processes each decision. Each lane still has its own env, random streams and
  partners, so which worker holds it changes nothing.
- Actions, observations, rewards, dones and guess targets sit in shared memory; a worker answers
  with one byte, plus the trip records and final observations when a trip ended.
- Nobody sleeps between decisions (`--spin-ms`): the trainer and the workers poll for a few
  milliseconds before they block. On the lab hosts a process that sleeps for a millisecond wakes
  on a slowed-down core, which cost more than half of the old speed. Workers block during the PPO
  update (the trainer tells them when a rollout is over), so the update gets the cores.
- The next trips' scenes are built ahead (`--prefetch N` trips, default 2), in slices of about
  0.1 ms, while a worker waits: early in the gap between two decisions and during the PPO update.
  A lane draws its trips exactly as before; it only looks ahead on a copy of its random stream to
  know which scenes to build (`Lane._plan`). If the look-ahead was wrong (the mix of scene kinds
  moved, `--ramp-from`) or not finished, the scene is built on the spot, as before.
- A frozen pool partner acts through its own layers directly (`FrozenPartner`): the same numbers
  as SB3's `predict`, without its per-call overhead.
"""

from __future__ import annotations

import argparse
import copy
import dataclasses
import mmap
import multiprocessing as mp
import os
import pickle
import select
import struct
import time
import traceback
from collections import deque

import numpy as np
import train_ppo as tp

from who_leads.envs.tidycarry.env import TidyCarryEnv
from who_leads.envs.tidycarry.mirror import mirror_action, mirror_obs
from who_leads.envs.tidycarry.partners import Scripted
from who_leads.envs.tidycarry.scene import TEST_SEED_BASE, Scene

MAIN_SPIN = 0.05  # s the trainer polls for the workers' answers before it blocks
LANE_COST = {"pool": 1.15, "scripted": 1.0, "self": 1.0}  # rough step time, to balance workers


class FrozenPartner:
    """A frozen pool partner's action for one observation row: the numbers of
    `model.predict(norm.normalize_obs(row), deterministic=True)` (SB3), computed with the policy's
    own layers. Checked against `predict` on sample rows when it is built; a policy it cannot
    reproduce exactly keeps using `predict`."""

    def __init__(self, model, norm):
        import torch

        self.torch, self.model, self.norm = torch, model, norm
        pol = model.policy
        self.direct = False
        try:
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
    for name, path in tp.pool_spec(a):
        model, norm, _ = tp.load_partner(path)
        out.append((name, FrozenPartner(model, norm), tp.run_cfg(path) or {}))
    return out


def lane_partners(a, lane: int, pool: list[tuple] | None):
    """A lane's partners: its own state (a pool partner's Reader, a scripted partner's
    personality) on the worker's shared models."""
    kind = tp.lane_kind(a, lane)
    if kind == "pool":
        return [(name, actor, tp.make_reader(cfg)) for name, actor, cfg in pool]
    if kind == "scripted":
        return [(f"s:{style}", Scripted(style), w) for style, w in tp.scripted_spec(a)]
    return None


class Lane:
    """One lane: `train_ppo._worker_body` as an object. `step(actions)` returns what the worker
    used to send for a "step" (obs, reward, terminated, truncated, trip record, final obs, guess
    targets) and `reset()` what it sent for a "reset". Same order of every random draw and of
    every env call, so the numbers are the same to the last bit
    (tests/test_tidycarry_speed.py)."""

    def __init__(self, a, lane: int, partners=None, ahead: int = 0):
        self.a, self.lane, self.partners, self.ahead = a, lane, partners, ahead
        self.params = tp.train_params(a)
        kinds, probs = tp.parse_scenes(a.scenes)
        self.p_start = None
        if a.ramp_from:
            k0, p0 = tp.parse_scenes(a.ramp_from)
            kinds = list(dict.fromkeys(kinds + k0))
            p_end = np.zeros(len(kinds))
            for k, w in zip(*tp.parse_scenes(a.scenes), strict=True):
                p_end[kinds.index(k)] += w
            self.p_start = np.zeros(len(kinds))
            for k, w in zip(k0, p0, strict=True):
                self.p_start[kinds.index(k)] += w
            probs = p_end
        self.kinds, self.probs = kinds, probs
        self.decisions = 0
        self.rng = np.random.default_rng([a.seed, lane])
        self.env = TidyCarryEnv(kinds[0], self.params)
        self.reader = tp.make_reader(a)
        self.reward = tp.Reward(a)
        self.radius = self.params.success_radius
        self.seats_total = tp.transitions_per_step(a)
        self.prng = np.random.default_rng([a.seed, lane, 77])
        self.seat, self.partner, self.mirrored = 0, None, False
        self.flip = None  # self-play: the seat that plays this trip through the mirror
        self.self_mirror = getattr(a, "self_mirror", 0.0)
        self.scripted = bool(partners) and isinstance(partners[0][1], Scripted)
        self.weights = (tp.normalized([p[2] for p in partners], "--scripted")
                        if self.scripted else None)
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
                self.params, wrist_noise_force=frac * self.params.wrist_noise_force,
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
        self.misses += kind in tp.EXAM_LIKE
        if job is None:
            return tp.make_scene(kind, seed, self.params)
        while True:  # started but not finished: finish it now
            try:
                next(job)
            except StopIteration as done:
                return done.value

    def _plan(self) -> None:
        """Look `ahead` trips ahead on a copy of the scene stream and queue the scenes worth
        building early (the kinds with a route check)."""
        if not self.ahead:
            return
        peek, want = copy.deepcopy(self.rng), {}
        for _ in range(self.ahead):
            key = self._draw(peek)
            if key[0] in tp.EXAM_LIKE and key not in want:
                want[key] = self.jobs.get(key) or tp.make_scene_steps(*key, self.params)
        self.jobs = want

    def prefetch(self, depth: int) -> bool:
        """Do one slice of work on the scene `depth` trips ahead; False if it needs none."""
        if depth >= len(self.jobs):
            return False
        key = list(self.jobs)[depth]
        job = self.jobs[key]
        if isinstance(job, Scene):
            return False
        try:
            next(job)
        except StopIteration as done:
            self.jobs[key] = done.value
        return True

    def _new_episode(self):
        kind, seed = self._draw(self.rng)
        env = self.env
        env.task = tp.task_of(kind)
        self._set_noise()
        obs, info = env.reset(scene=self._scene(kind, seed))
        self._plan()
        if self.reader:
            self.reader.reset()
        for p in self.partners or ():
            if not self.scripted and p[2] is not None:  # a pool partner's own Reader
                p[2].reset()
        return tp._obs(env, obs), info["goal_distance"], kind

    def _pick(self) -> None:  # after _new_episode(): a scripted partner draws from the scene
        prng, partners = self.prng, self.partners
        if not partners:
            self.flip = (int(prng.integers(2))
                         if self.self_mirror and prng.random() < self.self_mirror else None)
            return
        self.seat = int(prng.integers(2))
        if self.scripted:
            self.partner = partners[int(prng.choice(len(partners), p=self.weights))]
            self.partner[1].reset(self.env, 1 - self.seat, prng)
            self.mirrored = False
        else:
            self.partner = partners[int(prng.integers(len(partners)))]
            self.mirrored = bool(self.a.pool_mirror) and bool(prng.random() < self.a.pool_mirror)

    def _begin(self) -> np.ndarray:
        obs, self.dist, self.kind = self._new_episode()
        self._pick()
        self.pobs = obs
        self.phi = tp.clearance_potential(self.env, self.a.r_clear, self.a.clear_dist)
        return obs

    def _trip_name(self) -> str:
        if self.partners:
            return f"{self.kind}@{self.partner[0]}{'~m' if self.mirrored else ''}"
        return f"{self.kind}~m" if self.flip is not None else self.kind

    def _mine(self, o: np.ndarray) -> np.ndarray:
        o = np.array(self.reader.obs(o) if self.reader else o, np.float32)
        if self.partners:
            return o[self.seat:self.seat + 1]
        if self.flip is not None:
            o[self.flip] = tp.mirror_policy_obs(o[self.flip])
        return o

    def _guess_targets(self, act: np.ndarray) -> np.ndarray:
        if self.partners:
            return tp.partner_in_my_frame(act[1 - self.seat])[None]
        return np.stack([tp.partner_in_my_frame(act[1 - i], self.flip == i) for i in range(2)])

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
                po = mirror_obs(self.pobs) if self.mirrored else self.pobs  # the partner's view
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
            phi2 = 0.0 if term else tp.clearance_potential(env, a.r_clear, a.clear_dist)
            r += a.gamma * phi2 - self.phi
            self.phi = phi2
        self.dist = info["goal_distance"]
        o = tp._obs(env, o)
        if term or trunc:
            ep = {"outcome": info["outcome"], "clean": bool(info["clean"]),
                  "kind": self._trip_name(),
                  "time": info["time"], "bump_decisions": info["bump_decisions"]}
            final = self._mine(o)
            return self._mine(self._begin()), r, term, trunc, ep, final, guess
        self.pobs = o
        return self._mine(o), r, False, False, None, None, guess


# -------------------------------------------------------------------------------------------------
# workers: several lanes each, shared memory, no sleeping between decisions
# -------------------------------------------------------------------------------------------------


def share(shape, dtype) -> np.ndarray:
    """A zeroed array in anonymous shared memory (seen by processes forked after this call)."""
    size = max(1, int(np.prod(shape)) * np.dtype(dtype).itemsize)
    return np.frombuffer(mmap.mmap(-1, size), dtype=dtype)[:int(np.prod(shape))].reshape(shape)


def assign(a, n_workers: int) -> list[list[int]]:
    """Lanes per worker: the costliest lane first, each to the worker with the least work."""
    groups, load = [[] for _ in range(n_workers)], [0.0] * n_workers
    cost = [LANE_COST[tp.lane_kind(a, lane)] for lane in range(a.lanes)]
    for lane in sorted(range(a.lanes), key=lambda i: (-cost[i], i)):
        w = load.index(min(load))
        groups[w].append(lane)
        load[w] += cost[lane]
    return [sorted(g) for g in groups]


def _send(fd: int, tag: bytes, payload=None) -> None:
    """One message: a tag byte, then (if any) a 4-byte length and the pickled payload."""
    if payload is None:
        os.write(fd, tag)
        return
    body = pickle.dumps(payload, protocol=pickle.HIGHEST_PROTOCOL)
    data = memoryview(tag + struct.pack("<I", len(body)) + body)
    while data:  # the pipe may take a large message in pieces
        try:
            data = data[os.write(fd, data):]
        except BlockingIOError:
            select.select([], [fd], [])


def _read(fd: int, n: int) -> bytes:
    """Exactly n bytes from a non-blocking pipe (the sender is writing them now)."""
    out = b""
    while len(out) < n:
        try:
            got = os.read(fd, n - len(out))
        except BlockingIOError:
            select.select([fd], [], [])
            continue
        if not got:
            raise EOFError
        out += got
    return out


class Inbox:
    """A worker's end of the command pipe. `get()` waits for the next command byte without
    sleeping at first. It does spare work (`spare()` runs one slice, False = nothing to do) only
    in the first half of the shortest gap between two decisions seen lately, so a command hardly
    ever waits for a slice; then it polls (with `spin` = 0 it blocks instead). After PATIENCE
    seconds, or at once after `pause()` (the trainer said a PPO update comes), it does the
    remaining spare work and blocks."""

    PATIENCE = 0.003

    def __init__(self, fd: int, spin: float, spare):
        os.set_blocking(fd, False)
        self.fd, self.spin, self.spare = fd, spin, spare
        self.patience = max(spin, self.PATIENCE)
        self.gaps: deque = deque(maxlen=64)
        self.safe, self.paused, self.last = 0.0, False, b""
        self.spare_s = 0.0  # seconds of spare work done

    def pause(self) -> None:
        self.paused = True

    def get(self) -> bytes:
        clock = time.perf_counter
        t0, work, long = clock(), True, self.paused
        while True:
            try:
                b = os.read(self.fd, 1)
                break
            except BlockingIOError:
                pass
            now = clock()
            long = long or now - t0 > self.patience
            if work and (long or now - t0 < self.safe):
                work = self.spare()
                self.spare_s += clock() - now
            elif long:
                select.select([self.fd], [], [])
            elif not self.spin:
                select.select([self.fd], [], [], self.patience - (now - t0) + 1e-4)
        if b == b"s" and self.last == b"s" and not self.paused:  # a gap between two decisions
            self.gaps.append(clock() - t0)
            self.safe = 0.5 * min(self.gaps)
        self.paused, self.last = False, b
        return b


def _serve(lane_ids: list[int], a_dict: dict, bufs: dict, rows: dict, cmd_fd: int, rep_fd: int,
           close_fds: list[int], ahead: int, spin: float, wid: int) -> None:
    """A worker: step its lanes on command, build coming scenes in between."""
    for fd in close_fds:  # the parent's ends of every pipe made before this fork
        os.close(fd)
    try:
        a = argparse.Namespace(**a_dict)
        pool = None
        if any(tp.lane_kind(a, i) == "pool" for i in lane_ids):
            import torch

            torch.set_num_threads(1)
            pool = load_pool(a)
        lanes = [Lane(a, i, lane_partners(a, i, pool), ahead) for i in lane_ids]
        act, obs, guess, rew, done, busy = (bufs[k] for k in
                                            ("act", "obs", "guess", "rew", "done", "busy"))

        def spare() -> bool:
            for depth in range(ahead):  # every lane's next trip before anyone's second
                for ln in lanes:
                    if ln.prefetch(depth):
                        return True
            return False

        inbox = Inbox(cmd_fd, spin, spare)
        clock = time.perf_counter
        while True:
            cmd = inbox.get()
            t0 = clock()
            if cmd == b"s":
                ended = []
                for ln in lanes:
                    sl = rows[ln.lane]
                    o, r, term, trunc, ep, final, g = ln.step(act[sl])
                    obs[sl], guess[sl], rew[ln.lane], done[ln.lane] = o, g, r, term or trunc
                    if ep is not None:
                        ended.append((ln.lane, term, trunc, ep, final))
                busy[wid, 0] += clock() - t0
                busy[wid, 1] = inbox.spare_s
                busy[wid, 2] = sum(ln.misses for ln in lanes)
                _send(rep_fd, b"1", ended) if ended else _send(rep_fd, b"0")
            elif cmd == b"p":
                inbox.pause()
            elif cmd == b"r":
                for ln in lanes:
                    obs[rows[ln.lane]] = ln.reset()
                _send(rep_fd, b"0")
            else:  # b"c", or b"": the trainer is gone
                return
    except BaseException:
        try:
            _send(rep_fd, b"E", traceback.format_exc())
        except OSError:
            pass


class FastLanes:
    """The trainer's side: all lanes as one batch. `reset()` -> obs; `step(actions)` -> (obs,
    rewards, dones, infos, guess), the arrays and info dicts `LaneVecEnv.step_wait` builds (guess
    is the first half of its guess-log entry). `pause_every`: decisions per rollout; after each,
    the workers are told a pause (the PPO update) follows."""

    def __init__(self, a, workers: int = 0, ahead: int = 2, spin_ms: float = 5.0,
                 pause_every: int = 0):
        cores = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()
        self.n_workers = min(a.lanes, workers or max(1, cores - 1))
        if self.n_workers + 1 > cores:  # polling needs a core per process
            spin_ms = 0.0
        self.spin, self.pause_every = spin_ms / 1e3, pause_every
        self.n_lanes = a.lanes
        self.seats = [1 if tp.lane_kind(a, lane) != "self" else 2 for lane in range(a.lanes)]
        cut = np.cumsum([0] + self.seats)
        self.rows = {lane: slice(int(cut[lane]), int(cut[lane + 1])) for lane in range(a.lanes)}
        self.n_seats = int(cut[-1])
        self.lane_of = np.repeat(np.arange(a.lanes), self.seats)  # seat -> lane
        dim = tp.policy_obs_dim(a.reader, a.reader_long)
        self.bufs = {"act": share((self.n_seats, 3), np.float32),
                     "obs": share((self.n_seats, dim), np.float32),
                     "guess": share((self.n_seats, 3), np.float32),
                     "rew": share((a.lanes,), np.float64), "done": share((a.lanes,), np.bool_),
                     # per worker: seconds stepping, seconds of spare work, scenes not ready
                     "busy": share((self.n_workers, 3), np.float64)}
        self.groups = assign(a, self.n_workers)
        ctx = mp.get_context("fork")
        self.cmd, self.rep, self.procs = [], [], []
        for wid, lane_ids in enumerate(self.groups):
            cmd_r, cmd_w = os.pipe()
            rep_r, rep_w = os.pipe()
            p = ctx.Process(target=_serve, daemon=True,
                            args=(lane_ids, vars(a), self.bufs, self.rows, cmd_r, rep_w,
                                  [*self.cmd, *self.rep, cmd_w, rep_r], ahead, self.spin, wid))
            p.start()
            os.close(cmd_r)
            os.close(rep_w)
            os.set_blocking(rep_r, False)
            self.cmd.append(cmd_w)
            self.rep.append(rep_r)
            self.procs.append(p)
        self.episodes: list[dict] = []
        self.steps = 0
        self.wait_s = 0.0  # seconds spent in step(), from the commands to the last answer

    def _tell(self, cmd: bytes) -> None:
        for fd in self.cmd:
            os.write(fd, cmd)

    def _answers(self) -> list:
        """Wait for every worker's answer; the trip records of the lanes that ended, by lane."""
        ended, pending, clock = [], list(self.rep), time.perf_counter
        t_block = clock() + (MAIN_SPIN if self.spin else 0.0)
        while pending:
            left = []
            for fd in pending:
                try:
                    tag = os.read(fd, 1)
                except BlockingIOError:
                    left.append(fd)
                    continue
                if tag in (b"1", b"E"):
                    payload = pickle.loads(_read(fd, struct.unpack("<I", _read(fd, 4))[0]))
                    if tag == b"E":
                        raise RuntimeError(f"a lane worker failed:\n{payload}")
                    ended += payload
                elif tag != b"0":
                    raise RuntimeError("a lane worker died")
            pending = left
            if pending and clock() > t_block:
                select.select(pending, [], [], 1.0)
        return sorted(ended, key=lambda e: e[0])

    def reset(self) -> np.ndarray:
        self._tell(b"r")
        self._answers()
        return self.bufs["obs"].copy()

    def step(self, actions):
        t0 = time.perf_counter()
        self.bufs["act"][:] = np.asarray(actions).reshape(-1, 3)
        self._tell(b"s")
        ended = self._answers()
        self.steps += 1
        if self.pause_every and self.steps % self.pause_every == 0:
            self._tell(b"p")
        infos = [{} for _ in range(self.n_seats)]
        for lane, term, trunc, ep, final in ended:
            first = self.rows[lane].start
            for i in range(self.seats[lane]):
                info = infos[first + i]
                info["terminal_observation"] = final[i]
                info["TimeLimit.truncated"] = bool(trunc and not term)
                if i == 0:
                    info["episode_outcome"] = ep
                    self.episodes.append(ep)
        b = self.bufs
        out = (b["obs"].copy(), b["rew"][self.lane_of].astype(np.float32),
               b["done"][self.lane_of], infos, b["guess"].copy())
        self.wait_s += time.perf_counter() - t0
        return out

    def stats(self) -> dict:
        """Where the time went, summed since the start: seconds in step() (from the commands to
        the last answer), and per worker the seconds stepping lanes, the seconds building scenes
        ahead, and the trips whose scene was not ready."""
        busy = self.bufs["busy"].copy()
        return {"steps": self.steps, "step_wait_s": self.wait_s, "worker_step_s": busy[:, 0],
                "prefetch_s": busy[:, 1], "scenes_not_ready": busy[:, 2]}

    def close(self) -> None:
        for fd in self.cmd:
            try:
                os.write(fd, b"c")
            except OSError:
                pass
        for p in self.procs:
            p.join(timeout=5)
        for fd in (*self.cmd, *self.rep):
            try:
                os.close(fd)
            except OSError:
                pass
        self.cmd, self.rep = [], []
