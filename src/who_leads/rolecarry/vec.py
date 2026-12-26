"""Many CarryEpisodes in worker processes, stepped in lock step for PPO.

Each worker owns `envs_per_worker` episodes (TidyCarryEnv + scripted RolePartner + reward), draws
scenes from memory-mapped scene banks (bank.py) with the configured task mix, puts the learner in a
random seat every episode, and resets finished episodes itself. The main process only sees arrays:

    obs (N, obs_dim), g (N, g_dim) critic input, role (N, 2) partner role label, reward (N,),
    terminated (N,), truncated (N,), g_final (N, g_dim) critic input at the end of a truncated
    episode (for the time-out bootstrap; zeros elsewhere), and the summaries of the episodes that
    ended.

Options: `action_repeat` k holds each learner action for k decisions (the env still runs at 25 Hz;
rewards are summed over the k decisions, the observation is the one after the last; the checkpoint
stores k and `RoleCarryAgent` holds its actions the same way in evaluation). `start_curriculum`
(curriculum.py, training only) moves some episode starts part of the way along the route.
"""

from __future__ import annotations

import multiprocessing as mp
from dataclasses import dataclass, field

import numpy as np

from who_leads.envs.tidycarry import Params
from who_leads.rolecarry.bank import SceneBank
from who_leads.rolecarry.curriculum import StartCurriculum, advanced_start
from who_leads.rolecarry.features import FeatureConfig
from who_leads.rolecarry.partners import RolePartner
from who_leads.rolecarry.runner import CarryEpisode, RewardConfig, g_dim


@dataclass
class WorkerConfig:
    banks: dict[str, str]  # task -> bank folder
    task_weights: dict[str, float]
    envs_per_worker: int = 16
    seed: int = 0
    params: dict = field(default_factory=dict)  # Params overrides (training rules)
    reward: dict = field(default_factory=dict)
    features: dict = field(default_factory=dict)
    partner: dict = field(default_factory=dict)  # RolePartner keyword arguments
    action_repeat: int = 1  # decisions per learner action
    start_curriculum: dict | None = None  # StartCurriculum keyword arguments; None = off
    critic_goal: bool = False  # critic input gets the bar-centre goal terms (runner.g_dim)


class _Worker:
    def __init__(self, cfg: WorkerConfig, index: int):
        self.rng = np.random.default_rng([cfg.seed, index, 1])
        self.params = Params(**cfg.params)
        self.banks = {t: SceneBank(path) for t, path in cfg.banks.items()}
        tasks = sorted(cfg.task_weights)
        w = np.array([cfg.task_weights[t] for t in tasks], float)
        self.tasks, self.task_p = tasks, w / w.sum()
        rc, fc = RewardConfig(**cfg.reward), FeatureConfig(**cfg.features)
        self.eps = []
        for k in range(cfg.envs_per_worker):
            prng = np.random.default_rng([cfg.seed, index, 2, k])
            partner = RolePartner(prng, self.params, **cfg.partner)
            self.eps.append(CarryEpisode(partner, self.params, rc, fc, critic_goal=cfg.critic_goal))
        self.repeat = max(1, int(cfg.action_repeat))
        sc = cfg.start_curriculum
        self.cur = StartCurriculum(**sc) if sc is not None else None

    def _reset_one(self, ep: CarryEpisode) -> None:
        task = self.tasks[int(self.rng.choice(len(self.tasks), p=self.task_p))]
        bank = self.banks[task]
        i = int(self.rng.integers(len(bank)))
        scene, routes = bank.scenes[i], bank.routes(i)
        ep.start_skip = 0.0
        if self.cur is not None:
            skip = self.cur.draw(self.rng)
            scene, ep.start_skip = advanced_start(
                scene, routes, skip, self.params, self.cur.min_left_m
            )
        ep.reset(scene, routes, int(self.rng.integers(2)))

    def reset(self):
        for ep in self.eps:
            self._reset_one(ep)
        return self._pack()

    def _pack(self):
        obs = np.stack([ep.obs for ep in self.eps])
        g = np.stack([ep.g() for ep in self.eps])
        role = np.stack([ep.role_target() for ep in self.eps])
        return obs, g, role

    def step(self, actions: np.ndarray):
        k = len(self.eps)
        rew = np.zeros(k, np.float32)
        term = np.zeros(k, bool)
        trunc = np.zeros(k, bool)
        g_final = None
        summaries = []
        for i, ep in enumerate(self.eps):
            for _ in range(self.repeat):
                _, r, te, tr, info = ep.step(actions[i])
                rew[i] += r
                if te or tr:
                    break
            term[i], trunc[i] = te, tr
            if te or tr:
                if tr:
                    if g_final is None:
                        g_final = np.zeros((k, g_dim(ep.obs_dim, ep.critic_goal)), np.float32)
                    g_final[i] = ep.g()
                summ = ep.episode_summary(info)
                summ["start_skip"] = ep.start_skip
                if self.cur is not None:
                    self.cur.record(ep.start_skip, summ["success"])
                    summ["cur_level"] = self.cur.level
                summaries.append(summ)
                self._reset_one(ep)
        obs, g, role = self._pack()
        return obs, g, role, rew, term, trunc, g_final, summaries


def _run(remote, cfg: WorkerConfig, index: int) -> None:
    import torch

    torch.set_num_threads(1)
    w = _Worker(cfg, index)
    while True:
        cmd, data = remote.recv()
        if cmd == "reset":
            remote.send(w.reset())
        elif cmd == "step":
            remote.send(w.step(data))
        elif cmd == "cur_get":
            remote.send(w.cur.state() if w.cur is not None else None)
        elif cmd == "cur_set":
            if w.cur is not None and data is not None:
                w.cur.load_state(data)
            remote.send(None)
        elif cmd == "close":
            remote.close()
            return


class VecCarry:
    """`n_workers` processes x `cfg.envs_per_worker` episodes."""

    def __init__(self, cfg: WorkerConfig, n_workers: int):
        ctx = mp.get_context("forkserver")
        self.k = cfg.envs_per_worker
        self.n = n_workers * self.k
        self.remotes, self.procs = [], []
        for i in range(n_workers):
            a, b = ctx.Pipe()
            p = ctx.Process(target=_run, args=(b, cfg, i), daemon=True)
            p.start()
            b.close()
            self.remotes.append(a)
            self.procs.append(p)

    def reset(self):
        for r in self.remotes:
            r.send(("reset", None))
        parts = [r.recv() for r in self.remotes]
        return tuple(np.concatenate([p[i] for p in parts]) for i in range(3))

    def step(self, actions: np.ndarray):
        for i, r in enumerate(self.remotes):
            r.send(("step", actions[i * self.k : (i + 1) * self.k]))
        parts = [r.recv() for r in self.remotes]
        obs, g, role, rew, term, trunc = (np.concatenate([p[i] for p in parts]) for i in range(6))
        gd = g.shape[1]
        g_final = np.concatenate(
            [p[6] if p[6] is not None else np.zeros((self.k, gd), np.float32) for p in parts]
        )
        summaries = [s for p in parts for s in p[7]]
        return obs, g, role, rew, term, trunc, g_final, summaries

    def curriculum_state(self) -> list:
        """Each worker's StartCurriculum state (None when the curriculum is off)."""
        for r in self.remotes:
            r.send(("cur_get", None))
        return [r.recv() for r in self.remotes]

    def load_curriculum_state(self, states: list) -> None:
        """Restore `curriculum_state()` output (a resumed run with as many workers)."""
        for r, s in zip(self.remotes, states, strict=True):
            r.send(("cur_set", s))
        for r in self.remotes:
            r.recv()

    def close(self) -> None:
        for r in self.remotes:
            try:
                r.send(("close", None))
            except (BrokenPipeError, OSError):
                pass
        for p in self.procs:
            p.join(timeout=5)
            if p.is_alive():
                p.terminate()
