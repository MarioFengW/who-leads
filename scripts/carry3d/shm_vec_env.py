"""SubprocVecEnv with a shared-memory fast path for the per-decision step (training transport).

SB3's SubprocVecEnv pickles every action and every (obs, reward, done, info, reset_info) reply through a
pipe, once per lane per decision. ShmSubprocVecEnv keeps one shared array block per run instead: the main
process writes all actions into it and wakes each worker with a one-byte message; a worker writes its
observation and reward into it and answers with one byte. Only steps that need more (an episode end with its
terminal observation and outcome, a non-empty info, an observation, reward or action of another type) go
through SB3's pickled path, so every returned array, info dict and reset info is exactly what SubprocVecEnv
returns (same values, dtypes and keys; tests/carry3d/test_shm_vec_env.py). All other commands (reset,
env_method, get_attr, close, ...) use SB3's protocol unchanged.
"""
from __future__ import annotations

import os
import tempfile
from typing import Any

import gymnasium as gym
import numpy as np
from multiprocessing.reduction import ForkingPickler
from stable_baselines3.common.vec_env import SubprocVecEnv
from stable_baselines3.common.vec_env.base_vec_env import CloudpickleWrapper
from stable_baselines3.common.vec_env.patch_gym import _patch_env
from stable_baselines3.common.vec_env.subproc_vec_env import _stack_obs

STEP = b"s"  # main -> worker: step with the action in the shared block
FAST = b"\x00"  # worker -> main: obs and reward are in the shared block, not done, info {"TimeLimit.truncated": False}
_MID_INFO = {"TimeLimit.truncated": False}  # what SB3's worker returns for a running episode with an empty info


def _layout(n, obs_space, act_space):
    """Byte offsets of the shared block: obs (n, *obs shape), action (n, *action shape), reward (n,) float64."""
    sizes = [(n, *obs_space.shape), (n, *act_space.shape), (n,)]
    dtypes = [np.dtype(obs_space.dtype), np.dtype(act_space.dtype), np.dtype(np.float64)]
    out, off = [], 0
    for shape, dt in zip(sizes, dtypes):
        off = -(-off // 64) * 64
        out.append((off, shape, dt))
        off += int(np.prod(shape)) * dt.itemsize
    return out, max(off, 1)


def _views(buf, layout):
    return [np.ndarray(shape, dt, buffer=buf, offset=off) for off, shape, dt in layout]


def _worker(remote, parent_remote, env_fn_wrapper: CloudpickleWrapper) -> None:  # noqa: C901
    """SB3's subproc worker (same commands, same replies) plus the shared-block step."""
    from stable_baselines3.common.env_util import is_wrapped

    parent_remote.close()
    env = _patch_env(env_fn_wrapper.var())
    reset_info: dict[str, Any] | None = {}
    obs_buf = act_buf = rew_buf = None
    idx, mm = None, None
    while True:
        try:
            msg = remote.recv_bytes()
            if msg == STEP:
                observation, reward, terminated, truncated, info = env.step(act_buf[idx].copy())
                done = terminated or truncated
                info["TimeLimit.truncated"] = truncated and not terminated
                if done:
                    info["terminal_observation"] = observation
                    observation, reset_info = env.reset()
                if (not done and type(done) is bool and type(reward) is float and info == _MID_INFO
                        and type(info["TimeLimit.truncated"]) is bool and type(observation) is np.ndarray
                        and observation.dtype == obs_buf.dtype and observation.shape == obs_buf.shape[1:]):
                    obs_buf[idx] = observation
                    rew_buf[idx] = reward
                    remote.send_bytes(FAST)
                else:
                    remote.send((observation, reward, done, info, reset_info))
                continue
            cmd, data = ForkingPickler.loads(msg)
            if cmd == "shm_attach":
                path, layout, idx = data
                mm = np.memmap(path, np.uint8, mode="r+")
                obs_buf, act_buf, rew_buf = _views(mm, layout)
                remote.send(True)
            elif cmd == "step":
                observation, reward, terminated, truncated, info = env.step(data)
                done = terminated or truncated
                info["TimeLimit.truncated"] = truncated and not terminated
                if done:
                    info["terminal_observation"] = observation
                    observation, reset_info = env.reset()
                remote.send((observation, reward, done, info, reset_info))
            elif cmd == "reset":
                maybe_options = {"options": data[1]} if data[1] else {}
                observation, reset_info = env.reset(seed=data[0], **maybe_options)
                remote.send((observation, reset_info))
            elif cmd == "render":
                remote.send(env.render())
            elif cmd == "close":
                env.close()
                remote.close()
                break
            elif cmd == "get_spaces":
                remote.send((env.observation_space, env.action_space))
            elif cmd == "env_method":
                method = env.get_wrapper_attr(data[0])
                remote.send(method(*data[1], **data[2]))
            elif cmd == "get_attr":
                remote.send(env.get_wrapper_attr(data))
            elif cmd == "has_attr":
                try:
                    env.get_wrapper_attr(data)
                    remote.send(True)
                except AttributeError:
                    remote.send(False)
            elif cmd == "set_attr":
                remote.send(setattr(env, data[0], data[1]))
            elif cmd == "is_wrapped":
                remote.send(is_wrapped(env, data))
            else:
                raise NotImplementedError(f"`{cmd}` is not implemented in the worker")
        except EOFError:
            break
        except KeyboardInterrupt:
            break


class ShmSubprocVecEnv(SubprocVecEnv):
    """Drop-in SubprocVecEnv (same processes, start method, seeds and results) with the shared-block step."""

    def __init__(self, env_fns, start_method: str | None = None):
        import multiprocessing as mp

        self.waiting, self.closed = False, False
        n_envs = len(env_fns)
        if start_method is None:
            start_method = "forkserver" if "forkserver" in mp.get_all_start_methods() else "spawn"
        ctx = mp.get_context(start_method)
        self.remotes, self.work_remotes = zip(*[ctx.Pipe() for _ in range(n_envs)], strict=True)
        self.processes = []
        for work_remote, remote, env_fn in zip(self.work_remotes, self.remotes, env_fns, strict=True):
            process = ctx.Process(target=_worker, args=(work_remote, remote, CloudpickleWrapper(env_fn)), daemon=True)
            process.start()
            self.processes.append(process)
            work_remote.close()
        self.remotes[0].send(("get_spaces", None))
        observation_space, action_space = self.remotes[0].recv()
        super(SubprocVecEnv, self).__init__(n_envs, observation_space, action_space)
        self._fast_ok = isinstance(observation_space, gym.spaces.Box) and isinstance(action_space, gym.spaces.Box)
        self._last_reset_infos: list[Any] = [{} for _ in range(n_envs)]
        if self._fast_ok:
            layout, size = _layout(n_envs, observation_space, action_space)
            folder = "/dev/shm" if os.path.isdir("/dev/shm") else None
            fd, path = tempfile.mkstemp(prefix="cocarry_vec_", dir=folder)
            try:
                os.ftruncate(fd, size)
                os.close(fd)
                self._mm = np.memmap(path, np.uint8, mode="r+")
                self._obs, self._act, self._rew = _views(self._mm, layout)
                for i, remote in enumerate(self.remotes):
                    remote.send(("shm_attach", (path, layout, i)))
                for remote in self.remotes:
                    remote.recv()
            finally:
                os.unlink(path)  # the mappings stay valid; nothing is left on disk
        self._fast_sent = False
        self.fast_replies = self.full_replies = 0  # lane replies through the shared block / pickled

    def reset(self):
        obs = super().reset()
        self._last_reset_infos = list(self.reset_infos)
        return obs

    def step_async(self, actions: np.ndarray) -> None:
        if (self._fast_ok and isinstance(actions, np.ndarray) and actions.dtype == self._act.dtype
                and actions.shape == self._act.shape):
            self._act[...] = actions
            for remote in self.remotes:
                remote.send_bytes(STEP)
            self._fast_sent = True
        else:
            super().step_async(actions)
            self._fast_sent = False
        self.waiting = True

    def step_wait(self):
        if not self._fast_sent:
            out = super().step_wait()
            self._last_reset_infos = list(self.reset_infos)
            return out
        replies = [remote.recv_bytes() for remote in self.remotes]
        self.waiting = False
        n_fast = sum(r == FAST for r in replies)
        self.fast_replies += n_fast
        self.full_replies += len(replies) - n_fast
        if n_fast == len(replies):
            infos = tuple({"TimeLimit.truncated": False} for _ in replies)
            self.reset_infos = tuple(self._copy_reset_info(i) for i in range(self.num_envs))
            return self._obs.copy(), self._rew.copy(), np.zeros(self.num_envs, bool), infos
        # some lane needed the full reply: rebuild every lane's SB3 tuple and stack exactly as SB3 does
        results = []
        for i, r in enumerate(replies):
            if r == FAST:
                results.append((self._obs[i].copy(), float(self._rew[i]), False, {"TimeLimit.truncated": False},
                                self._copy_reset_info(i)))
            else:
                res = ForkingPickler.loads(r)
                self._last_reset_infos[i] = res[4]
                results.append(res)
        obs, rews, dones, infos, self.reset_infos = zip(*results, strict=True)
        return _stack_obs(obs, self.observation_space), np.stack(rews), np.stack(dones), infos

    def _copy_reset_info(self, i):
        """SB3's worker re-sends its last reset info with every step (a fresh unpickled copy each time)."""
        last = self._last_reset_infos[i]
        return ForkingPickler.loads(ForkingPickler.dumps(last)) if last else ({} if isinstance(last, dict) else last)

    def close(self) -> None:
        if not self.closed and self.waiting and self._fast_sent:
            for remote in self.remotes:
                remote.recv_bytes()
            self.waiting = False
        super().close()
