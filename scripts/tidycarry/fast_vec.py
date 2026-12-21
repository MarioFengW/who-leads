"""The fast lanes of train_ppo.py: how its lanes (`train_ppo.Lane`, the one definition of a lane's
trips) are run and talked to. The same numbers as the per-lane pipes (`--vec-env pipe`), several
times more robot steps per second. Numbers: docs/unified-env/v3/SPEED.md. Nothing here knows what
a lane does; new rewards, partners, Reader layouts or lane kinds go into `Lane`.

What is different from the pipes is only where the time goes:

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
- The next trips' scenes are built ahead (`--prefetch N` trips), in slices of about 0.1 ms, while
  a worker waits: early in the gap between two decisions and during the PPO update
  (`Lane.prefetch`; a lane draws its trips exactly as before and only looks ahead on a copy of
  its random stream). A scene that is not ready is built on the spot, as before.
"""

from __future__ import annotations

import argparse
import contextlib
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

MAIN_SPIN = 0.05  # s the trainer polls for the workers' answers before it blocks
LANE_COST = {"pool": 1.15, "scripted": 1.0, "self": 1.0}  # rough step time, to balance workers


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
    sleeping at first. It does spare work (`spare(heavy)` runs one slice, False = nothing to
    do) only in the first half of the shortest gap between two decisions seen lately, so a command
    hardly ever waits for a slice; then it polls (with `spin` = 0 it blocks instead). After
    PATIENCE seconds, or at once after `pause()` (the trainer said a PPO update comes), it does
    the remaining spare work, long slices included (`heavy` = True), and blocks."""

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
                work = self.spare(long)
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
           close_fds: list[int], ahead: int, spin: float, wid: int, core: int = -1) -> None:
    """A worker: step its lanes on command, build coming scenes in between. `core` >= 0: the
    only core it runs on."""
    if core >= 0:
        os.sched_setaffinity(0, {core})
    for fd in close_fds:  # the parent's ends of every pipe made before this fork
        os.close(fd)
    try:
        a = argparse.Namespace(**a_dict)
        pool = None
        if any(tp.lane_kind(a, i) == "pool" for i in lane_ids):
            import torch

            torch.set_num_threads(1)
            pool = tp.load_pool(a)
        lanes = [tp.Lane(a, i, tp.lane_partners(a, i, pool), ahead) for i in lane_ids]
        act, obs, guess, rew, done, busy = (bufs[k] for k in
                                            ("act", "obs", "guess", "rew", "done", "busy"))

        def spare(heavy: bool = False) -> bool:
            for depth in range(ahead):  # every lane's next trip before anyone's second
                for ln in lanes:
                    if ln.prefetch(depth, heavy):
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

    def __init__(self, a, workers: int = 0, ahead: int = 4, spin_ms: float = 5.0,
                 pause_every: int = 0, pin: str = "off"):
        cores = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()
        self.n_workers = min(a.lanes, workers or max(1, cores - 1))
        # pin: every worker on a core of its own ("lanes"), and the trainer's main thread on the
        # cores left over while a rollout is collected ("all"). Processes that poll are otherwise
        # stacked two on a core by the kernel now and then (a wake-up lands on a busy core and
        # stays), and the whole decision waits for the one that is not running.
        self._allowed, self._mine, pins = None, None, [-1] * self.n_workers
        if pin != "off":
            can = hasattr(os, "sched_setaffinity")
            allowed = sorted(os.sched_getaffinity(0)) if can else []
            if not can:
                print("fast lanes: not pinned (this platform cannot pin a process to a core)",
                      flush=True)
            elif self.n_workers < len(allowed):
                pins = allowed[:self.n_workers]
                if pin == "all":
                    self._allowed, self._mine = set(allowed), set(allowed[self.n_workers:])
                print(f"fast lanes: pinned, workers on cores {pins[0]}..{pins[-1]} (one each)"
                      + (f", the trainer's main thread on {sorted(self._mine)} while collecting"
                         if self._mine else ""), flush=True)
            else:
                print(f"fast lanes: not pinned ({self.n_workers} workers and the trainer need "
                      f"{self.n_workers + 1} cores, {len(allowed)} allowed)", flush=True)
        self._roaming = True  # the main thread may run on every allowed core
        if self.n_workers + 1 > cores:  # polling needs a core per process
            spin_ms = 0.0
        self.spin, self.pause_every = spin_ms / 1e3, pause_every
        self.n_lanes = a.lanes
        self.seats = [1 if tp.lane_kind(a, lane) != "self" else 2 for lane in range(a.lanes)]
        cut = np.cumsum([0] + self.seats)
        self.rows = {lane: slice(int(cut[lane]), int(cut[lane + 1])) for lane in range(a.lanes)}
        self.n_seats = int(cut[-1])
        self.lane_of = np.repeat(np.arange(a.lanes), self.seats)  # seat -> lane
        dim = tp.critic_lane.learner_obs_dim(a)  # --critic-lane adds the critic's columns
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
                                  [*self.cmd, *self.rep, cmd_w, rep_r], ahead, self.spin, wid,
                                  pins[wid]))
            p.start()
            os.close(cmd_r)
            os.close(rep_w)
            os.set_blocking(rep_r, False)
            self.cmd.append(cmd_w)
            self.rep.append(rep_r)
            self.procs.append(p)
        self.episodes: list[dict] = []
        self.steps = 0
        self.wait_s = 0.0  # seconds spent inside send() and finish(): what the trainer waits
        self._pending = False  # a decision was sent and finish() has not picked it up yet

    def _roam(self) -> None:
        """Between rollouts every thread of the trainer may use every allowed core again (the
        PPO update's threads too, also those created while the main thread was pinned)."""
        self._roaming = True
        try:
            tids = [int(t) for t in os.listdir("/proc/self/task")]
        except OSError:  # no /proc: the calling thread at least
            tids = [0]
        for tid in tids:
            with contextlib.suppress(OSError):  # a thread that has just ended
                os.sched_setaffinity(tid, self._allowed)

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
        if self._pending:  # a decision left unfinished (the caller failed in between): its
            self.finish()  # answers must not be read as the reset's
        self._tell(b"r")
        self._answers()
        return self.bufs["obs"].copy()

    def step(self, actions):
        self.send(actions)
        return self.finish()

    def send(self, actions) -> None:
        """Start one decision on every lane (`finish()` waits for it). What the trainer does in
        between runs while the lanes step, and is not counted as waiting."""
        if self._pending:
            raise RuntimeError("send() while a decision is still pending: call finish() first")
        t0 = time.perf_counter()
        if self._roaming and self._mine:  # a rollout begins: the main thread leaves the
            os.sched_setaffinity(0, self._mine)  # workers' cores (this call moves one thread)
            self._roaming = False
        self.bufs["act"][:] = np.asarray(actions).reshape(-1, 3)
        self._tell(b"s")
        self._pending = True
        self.wait_s += time.perf_counter() - t0

    def finish(self):
        if not self._pending:
            raise RuntimeError("finish() without a pending decision: call send() first")
        t0 = time.perf_counter()
        ended = self._answers()
        self._pending = False
        self.steps += 1
        if self.pause_every and self.steps % self.pause_every == 0:
            self._tell(b"p")
            if self._mine:
                self._roam()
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
        """Where the time went, summed since the start: seconds inside send() and finish() (the
        trainer's own work between the two is not in it), and per worker the seconds stepping
        lanes, the seconds building scenes ahead, and the trips whose scene was not ready."""
        busy = self.bufs["busy"].copy()
        return {"steps": self.steps, "step_wait_s": self.wait_s, "worker_step_s": busy[:, 0],
                "prefetch_s": busy[:, 1], "scenes_not_ready": busy[:, 2]}

    def close(self) -> None:
        if self._mine:
            self._roam()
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
