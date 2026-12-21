"""train_ppo --fast-collect (scripts/tidycarry/fast_collect.py) gives the numbers of SB3's own
collection loop, bit for bit: from the same seed, both loops are run for 3 rollouts with the PPO
update (and GuessPPO's guess phase) in between, and everything is compared after every step and
every rollout: what the callback sees (num_timesteps, SB3's locals), VecNormalize's statistics,
the torch random state, the rollout buffer (with returns and advantages), _last_obs and
_last_episode_starts, ep_info_buffer / ep_success_buffer, the logger's records and, at the end,
every policy parameter and the optimizer state. Once on a deterministic fake vec env (trip ends,
truncations with final observations, info dicts with episode records), once on the real lanes."""

import argparse
import os
import subprocess
import sys
import threading
from collections import deque
from pathlib import Path

import gymnasium as gym
import numpy as np
import pytest

pytest.importorskip("stable_baselines3")
import torch as th  # noqa: E402
from stable_baselines3 import PPO  # noqa: E402
from stable_baselines3.common.callbacks import BaseCallback  # noqa: E402
from stable_baselines3.common.logger import Logger  # noqa: E402
from stable_baselines3.common.policies import ActorCriticPolicy  # noqa: E402
from stable_baselines3.common.vec_env import VecNormalize  # noqa: E402
from stable_baselines3.common.vec_env.base_vec_env import VecEnv  # noqa: E402

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts" / "tidycarry"))
import fast_collect as fc  # noqa: E402
import train_ppo as tp  # noqa: E402
from noise import std_bounded  # noqa: E402

from who_leads.envs.tidycarry.guess import GuessFeedPolicy, GuessPolicy, GuessPPO  # noqa: E402

ROLLOUTS = 3
# the names SB3's collect_rollouts shows the callback (at each step and at the rollout's end; its
# leftover loop variables idx, done, terminal_obs and terminal_value are not compared)
SB3_LOCALS = ("n_rollout_steps", "n_steps", "obs_tensor", "actions", "values", "log_probs",
              "clipped_actions", "new_obs", "rewards", "dones", "infos")


class FakeLanes(VecEnv):
    """A deterministic vec env of `lanes` lanes with 2 seats each (like self-play lanes): the
    next observation depends on the actions, trips end now and then (a failure: terminated, or
    the time limit: truncated), each ended seat gets its final observation, the first seat of a
    lane its trip record (and an "episode" record and "is_success" as Monitor would write them),
    rewards vary; a guess log as train_ppo's vec envs keep it."""

    def __init__(self, lanes: int, dim: int, n_steps: int, seed: int = 3):
        n = 2 * lanes
        super().__init__(n, gym.spaces.Box(-np.inf, np.inf, (dim,), np.float32),
                         gym.spaces.Box(-1.0, 1.0, (3,), np.float32))
        self.rng = np.random.default_rng(seed)
        self.lanes, self.dim = lanes, dim
        self.mix = self.rng.normal(size=(3, dim)).astype(np.float32)
        self.state = self.rng.normal(2.0, 3.0, size=(n, dim)).astype(np.float32)
        self.age = np.zeros(lanes, int)
        self.guess_log: deque = deque(maxlen=n_steps)
        self.episodes: list = []

    def reset(self):
        return self.state.copy()

    def step_async(self, actions):
        self._actions = np.asarray(actions)

    def step_wait(self):
        n, rng = self.num_envs, self.rng
        self.state = (0.9 * self.state + self._actions @ self.mix
                      + rng.normal(size=self.state.shape).astype(np.float32))
        self.age += 1
        u = rng.random(self.lanes)
        term = u < 0.04
        trunc = ~term & (self.age >= 9 + (np.arange(self.lanes) % 5))
        ended = np.repeat(term | trunc, 2)
        rews = (np.repeat(rng.normal(size=self.lanes), 2) * 2.0 + 10.0 * np.repeat(term, 2)
                ).astype(np.float32)
        infos = [{} for _ in range(n)]
        obs = self.state.copy()
        for lane in np.flatnonzero(term | trunc):
            for s in (2 * lane, 2 * lane + 1):
                infos[s]["terminal_observation"] = obs[s].copy()
                infos[s]["TimeLimit.truncated"] = bool(trunc[lane])
            ep = {"outcome": "timeout" if trunc[lane] else "drop", "len": int(self.age[lane])}
            infos[2 * lane]["episode_outcome"] = ep
            infos[2 * lane]["episode"] = {"r": float(rews[2 * lane]), "l": int(self.age[lane])}
            infos[2 * lane]["is_success"] = bool(lane % 2)
            self.episodes.append(ep)
            fresh = rng.normal(size=(2, self.dim)).astype(np.float32)
            obs[2 * lane:2 * lane + 2] = fresh
            self.state[2 * lane:2 * lane + 2] = fresh
            self.age[lane] = 0
        self.guess_log.append((np.clip(self._actions, -1, 1) * 0.5, ended.copy()))
        return obs, rews, ended, infos

    def close(self):
        pass

    def get_attr(self, name, indices=None):
        return [None] * len(self._get_indices(indices))

    def set_attr(self, *a, **k):
        pass

    def env_method(self, *a, indices=None, **k):
        return [None] * len(self._get_indices(indices))

    def env_is_wrapped(self, w, indices=None):
        return [False] * len(self._get_indices(indices))


class Capture(Logger):
    """A logger that keeps every dumped row (wall-clock entries left out)."""

    def __init__(self):
        super().__init__(folder=None, output_formats=[])
        self.rows: list = []

    def dump(self, step: int = 0) -> None:
        self.rows.append((step, {k: v for k, v in self.name_to_value.items()
                                 if k not in ("time/fps", "time/time_elapsed")}))
        super().dump(step)


def _np(x):
    if isinstance(x, th.Tensor):
        return x.detach().clone().numpy()
    if isinstance(x, np.ndarray):
        return x.copy()
    if isinstance(x, dict):
        return {k: _np(v) for k, v in x.items()}
    if isinstance(x, list | tuple):
        return [_np(v) for v in x]
    return x


def _env_state(venv: VecNormalize) -> dict:
    return {"obs_mean": venv.obs_rms.mean.copy(), "obs_var": venv.obs_rms.var.copy(),
            "obs_count": venv.obs_rms.count, "ret_mean": np.copy(venv.ret_rms.mean),
            "ret_var": np.copy(venv.ret_rms.var), "ret_count": venv.ret_rms.count,
            "returns": venv.returns.copy(), "old_obs": np.copy(venv.old_obs),
            "old_reward": np.copy(venv.old_reward)}


class Record(BaseCallback):
    """Everything the loop shows a callback, and the state around it, at every call."""

    def __init__(self, venv):
        super().__init__()
        self.venv, self.log = venv, []

    def _on_rollout_start(self) -> None:
        self.log.append(("start", self.num_timesteps, self.model.num_timesteps,
                         th.get_rng_state().clone().numpy(), _env_state(self.venv),
                         _np(self.model._last_obs), _np(self.model._last_episode_starts)))

    def _on_step(self) -> bool:
        loc = {k: _np(self.locals[k]) for k in SB3_LOCALS}
        self.log.append(("step", self.n_calls, self.num_timesteps, loc,
                         th.get_rng_state().clone().numpy(), _env_state(self.venv),
                         list(self.model.ep_info_buffer), list(self.model.ep_success_buffer)))
        return True

    def _on_rollout_end(self) -> None:
        buf = self.model.rollout_buffer
        arrays = {k: getattr(buf, k).copy() for k in ("observations", "actions", "values",
                                                      "log_probs", "rewards", "episode_starts",
                                                      "returns", "advantages")}
        self.log.append(("end", self.num_timesteps, arrays, buf.pos, buf.full,
                         {k: _np(self.locals[k]) for k in SB3_LOCALS},
                         _np(self.model._last_obs), _np(self.model._last_episode_starts),
                         th.get_rng_state().clone().numpy(), _env_state(self.venv),
                         list(self.model.ep_info_buffer), list(self.model.ep_success_buffer)))


def _same(a, b, where="") -> None:
    """Bit-equal, recursively (NaN equals NaN; dtypes and shapes must match)."""
    if isinstance(a, dict):
        assert isinstance(b, dict) and a.keys() == b.keys(), f"{where}: keys"
        for k in a:
            _same(a[k], b[k], f"{where}.{k}")
    elif isinstance(a, list | tuple):
        assert isinstance(b, list | tuple) and len(a) == len(b), f"{where}: length"
        for i, (x, y) in enumerate(zip(a, b, strict=True)):
            _same(x, y, f"{where}[{i}]")
    elif isinstance(a, np.ndarray | np.generic):
        b = np.asarray(b)
        a = np.asarray(a)
        assert a.dtype == b.dtype and a.shape == b.shape, f"{where}: {a.dtype}{a.shape} vs " \
            f"{b.dtype}{b.shape}"
        a, b = a.reshape(-1), b.reshape(-1)
        assert np.array_equal(a.view(np.uint8) if a.dtype.kind == "f" else a,
                              b.view(np.uint8) if b.dtype.kind == "f" else b), f"{where}: values"
    else:
        assert type(a) is type(b) and (a == b or (a != a and b != b)), f"{where}: {a!r} != {b!r}"


def _build(kind: str, venv, n_steps: int, std_max=None, guess_log=None, seed: int = 5):
    kw = dict(n_steps=n_steps, batch_size=80, n_epochs=2, learning_rate=3e-4, gamma=0.99,
              gae_lambda=0.95, ent_coef=0.003, seed=seed, verbose=0,
              policy_kwargs={"net_arch": [32, 32]})
    if kind == "mlp":
        algo = std_bounded(PPO, std_max) if std_max is not None else PPO
        return algo("MlpPolicy", venv, **kw)
    algo = std_bounded(GuessPPO, std_max) if std_max is not None else GuessPPO
    policy = GuessFeedPolicy if kind == "feed" else GuessPolicy
    model = algo(policy, venv, guess_coef=0.5, guess_ahead=4,
                 guess_log=guess_log or (lambda: venv.venv.guess_log), **kw)
    if kind == "feed":  # a feed that is not zero, so it moves the actions from the first step
        with th.no_grad():
            model.policy.guess_feed_net.weight.copy_(th.linspace(-0.5, 0.5, 9).reshape(3, 3))
    return model


def _run(make_venv, kind: str, fast: bool, n_steps: int, std_max=None) -> dict:
    """ROLLOUTS rollouts (each followed by the update) with SB3's loop or the fast one."""
    th.set_num_threads(1)
    venv = make_venv()
    try:
        model = _build(kind, venv, n_steps, std_max)
        if std_max is not None:
            tp.clamp_std(model.policy, std_max)
        cap = Capture()
        model.set_logger(cap)
        rec = Record(venv)
        real, used = fc.collect, []
        if fast:
            assert fc.install(model)
            fc.collect = lambda *x: used.append(1) or real(*x)
        try:
            model.learn(total_timesteps=ROLLOUTS * n_steps * venv.num_envs, callback=rec)
        finally:
            fc.collect = real
        assert len(used) == (ROLLOUTS if fast else 0)  # the fast loop ran every rollout
        assert model.num_timesteps == ROLLOUTS * n_steps * venv.num_envs
        return {"log": rec.log, "logger": cap.rows,
                "params": {k: v.clone().numpy() for k, v in model.policy.state_dict().items()},
                "optim": _np(model.policy.optimizer.state_dict()["state"]),
                "rng": th.get_rng_state().numpy(), "np_rng": np.random.get_state()[1].copy(),
                "env": _env_state(venv), "last_obs": model._last_obs.copy(),
                "starts": model._last_episode_starts.copy(),
                "ep_info": list(model.ep_info_buffer), "ep_success": list(model.ep_success_buffer),
                "n_updates": model._n_updates, "episodes": list(venv.venv.episodes)}
    finally:
        venv.close()


def _compare(old: dict, new: dict) -> None:
    assert len(old["log"]) == len(new["log"])
    for i, (x, y) in enumerate(zip(old["log"], new["log"], strict=True)):
        assert x[0] == y[0], f"call {i}: {x[0]} vs {y[0]}"
        _same(x, y, f"call {i} ({x[0]})")
    for k in old:
        if k != "log":
            _same(old[k], new[k], k)


def _fake(kind: str):
    dim = 94 if kind == "mlp" else 40
    return lambda: VecNormalize(FakeLanes(5, dim, 24), norm_obs=True, norm_reward=True,
                                gamma=0.99)


@pytest.mark.parametrize("kind", ["mlp", "guess", "feed"])
@pytest.mark.parametrize("std_max", [None, 0.4])
def test_fake_lanes_same_numbers(kind, std_max):
    old = _run(_fake(kind), kind, False, 24, std_max)
    new = _run(_fake(kind), kind, True, 24, std_max)
    _compare(old, new)
    starts = [x for x in old["log"] if x[0] == "step"]
    infos = [s[3]["infos"] for s in starts]
    # the run met what it is meant to test
    assert sum(i.get("TimeLimit.truncated", False) for row in infos for i in row) >= 10
    assert sum("terminal_observation" in i and not i["TimeLimit.truncated"]
               for row in infos for i in row) >= 4
    assert len(old["ep_info"]) >= 10 and old["ep_success"]


def test_fake_lanes_without_reward_normalisation():
    def make():
        return VecNormalize(FakeLanes(4, 30, 16), norm_obs=True, norm_reward=False, gamma=0.99)

    _compare(_run(make, "mlp", False, 16), _run(make, "mlp", True, 16))


def _parse(argv) -> argparse.Namespace:
    """train_ppo's arguments for `argv`, without running it."""
    cap = {}
    orig = argparse.ArgumentParser.parse_args

    def grab(self, *x, **k):
        cap["a"] = orig(self, ["--output-dir", "/unused", *argv])
        raise SystemExit

    argparse.ArgumentParser.parse_args = grab
    try:
        tp.main()
    except SystemExit:
        pass
    finally:
        argparse.ArgumentParser.parse_args = orig
    return cap["a"]


@pytest.fixture
def short_trips(monkeypatch):
    """Trips of at most 1.2 s, so a short run meets the time limit (truncations)."""
    import dataclasses

    import lanes

    real = lanes.train_params
    monkeypatch.setattr(lanes, "train_params",
                        lambda a: dataclasses.replace(real(a), time_limit=1.2))


REAL = ["--lanes", "3", "--n-steps", "40", "--scenes", "T1:1,empty-short:1", "--workers", "2",
        "--prefetch", "1", "--seed", "4"]


@pytest.mark.parametrize("kind,vec", [("mlp", "fast"), ("mlp", "pipe"), ("guess", "fast"),
                                      ("feed", "pipe")])
def test_real_lanes_same_numbers(short_trips, kind, vec):
    extra = ["--reader", "2", "--reader-long", "1"] if kind != "mlp" else []
    a = _parse(REAL + ["--vec-env", vec] + extra)

    def make():
        return VecNormalize(tp.make_vec_env(a), norm_obs=True, norm_reward=True, gamma=0.99)

    std = 0.5 if kind == "guess" else None
    old = _run(make, kind, False, a.n_steps, std)
    new = _run(make, kind, True, a.n_steps, std)
    _compare(old, new)
    assert len(old["episodes"]) >= 6
    trunc = [i for x in old["log"] if x[0] == "step" for i in x[3]["infos"]
             if i.get("TimeLimit.truncated")]
    assert trunc, "no truncated trip met"


def test_unknown_layouts_fall_back(capsys):
    """Anything fast_collect does not write out keeps SB3's loop, with a note."""
    venv = _fake("mlp")()

    class Custom(ActorCriticPolicy):
        pass

    model = PPO(Custom, venv, n_steps=8, batch_size=16, seed=1, verbose=0,
                policy_kwargs={"net_arch": [8]})
    fc._noted.clear()
    assert not fc.install(model) and type(model) is PPO
    assert "policy class Custom" in capsys.readouterr().out
    elu = PPO("MlpPolicy", venv, n_steps=8, seed=1, policy_kwargs={"net_arch": [8],
                                                                   "activation_fn": th.nn.ELU})
    assert fc.why_not(elu) == "MLP layers"
    sde = PPO("MlpPolicy", venv, n_steps=8, seed=1, use_sde=True, policy_kwargs={"net_arch": [8]})
    assert fc.why_not(sde) == "gSDE"
    plain = PPO("MlpPolicy", venv.venv, n_steps=8, seed=1, policy_kwargs={"net_arch": [8]})
    assert fc.why_not(plain) == "vec env is not a plain VecNormalize"
    # installed, then the layout changes: that rollout falls back (and still runs)
    ok = PPO("MlpPolicy", venv, n_steps=8, batch_size=16, seed=1, verbose=0,
             policy_kwargs={"net_arch": [8]})
    assert fc.install(ok)
    ok.policy.mlp_extractor.policy_net.append(th.nn.Identity())
    ok.learn(16)
    assert "MLP layers" in capsys.readouterr().out
    assert ok.num_timesteps == 8 * venv.num_envs


def test_fast_collect_through_train_ppo(tmp_path):
    """Two short train_ppo runs, with and without --fast-collect: the same trips, the same
    progress.csv (but wall-clock columns) and the same final weights."""
    common = [sys.executable, str(Path(tp.__file__)), "--lanes", "2", "--n-steps", "32",
              "--batch-size", "64", "--epochs", "2", "--net", "32,32", "--scenes", "empty-short",
              "--robot-steps", "384", "--log-every", "64", "--eval-n", "0", "--workers", "2",
              "--reader", "1", "--guess-coef", "0.5", "--seed", "2"]
    runs = {}
    for name, flag in (("sb3", []), ("fast", ["--fast-collect"])):
        out = tmp_path / name
        r = subprocess.run(common + ["--output-dir", str(out)] + flag, capture_output=True,
                           text=True, timeout=600)
        assert r.returncode == 0, r.stderr[-2000:]
        assert "using Stable-Baselines3" not in r.stdout
        runs[name] = out
    import csv
    import json

    def rows(d):
        out = []
        for row in csv.DictReader(open(d / "progress.csv")):
            out.append({k: v for k, v in row.items()
                        if not k.startswith("speed/") and k not in ("time/fps",
                                                                    "time/time_elapsed")})
        return out

    def trips(d):
        return [{k: v for k, v in json.loads(x).items() if k != "elapsed_s"}
                for x in open(d / "outcomes.jsonl")]

    assert rows(runs["sb3"]) == rows(runs["fast"]) and len(rows(runs["sb3"])) == 3
    assert trips(runs["sb3"]) == trips(runs["fast"])
    a = GuessPPO.load(runs["sb3"] / "model.zip", device="cpu").policy.state_dict()
    b = GuessPPO.load(runs["fast"] / "model.zip", device="cpu").policy.state_dict()
    assert a.keys() == b.keys() and all(th.equal(a[k], b[k]) for k in a)


# ---- a decision that was sent is always picked up (review r3) ----
SMALL = ["--lanes", "3", "--n-steps", "40", "--scenes", "T1:1,empty-short:1", "--workers", "2",
         "--prefetch", "1", "--seed", "4", "--vec-env", "fast"]


def test_fast_lanes_refuse_calls_out_of_order():
    a = _parse(SMALL)
    venv = tp.make_vec_env(a)
    try:
        venv.reset()
        act = np.zeros((venv.num_envs, 3), np.float32)
        with pytest.raises(RuntimeError, match="without a pending"):
            venv.step_wait()
        venv.step_async(act)
        with pytest.raises(RuntimeError, match="still pending"):
            venv.step_async(act)
        venv.step_wait()
        with pytest.raises(RuntimeError, match="without a pending"):
            venv.step_wait()
    finally:
        venv.close()


def test_reset_after_an_unfinished_step_reads_its_own_answers():
    a = _parse(SMALL)
    rng = np.random.default_rng(0)
    venv = tp.make_vec_env(a)
    acts = [rng.uniform(-1, 1, (venv.num_envs, 3)).astype(np.float32) for _ in range(2)]
    venv.reset()
    venv.step(acts[0])
    want = [venv.reset(), venv.step(acts[1])[0]]
    venv.close()
    venv = tp.make_vec_env(a)
    try:
        venv.reset()
        venv.step_async(acts[0])  # sent, never waited for
        got = [venv.reset(), venv.step(acts[1])[0]]
        assert venv.lanes.steps == 2
    finally:
        venv.close()
    for w, g in zip(want, got, strict=True):
        np.testing.assert_array_equal(w, g)


def test_the_wait_counter_leaves_out_the_trainers_own_work():
    import time

    a = _parse(SMALL)
    venv = tp.make_vec_env(a)
    try:
        venv.reset()
        venv.step_async(np.zeros((venv.num_envs, 3), np.float32))
        time.sleep(0.4)  # the trainer's critic pass would run here
        venv.step_wait()
        assert venv.lanes.stats()["step_wait_s"] < 0.2
    finally:
        venv.close()


def test_a_failing_critic_pass_leaves_no_step_half_done(monkeypatch):
    th.set_num_threads(1)
    a = _parse(REAL + ["--vec-env", "fast"])
    venv = VecNormalize(tp.make_vec_env(a), norm_obs=True, norm_reward=True, gamma=0.99)
    try:
        model = _build("mlp", venv, a.n_steps)
        assert fc.install(model)
        real_act, calls = fc._Forward.act, [0]

        def act(self, obs):
            actions, rest = real_act(self, obs)
            calls[0] += 1
            if calls[0] == 5:
                def rest():
                    raise RuntimeError("injected: the critic failed")
            return actions, rest

        monkeypatch.setattr(fc._Forward, "act", act)
        with pytest.raises(RuntimeError, match="injected"):
            model.learn(total_timesteps=a.n_steps * venv.num_envs)
        lanes = venv.venv.lanes
        assert lanes.steps == 5 and not lanes._pending  # the fifth decision was picked up
        venv.venv.step_async(np.zeros((venv.num_envs, 3), np.float32))  # and the lanes go on
        venv.venv.step_wait()
        assert lanes.steps == 6
    finally:
        venv.close()


# ---- --pin-lanes: where processes run, never what they compute ----
needs_cores = pytest.mark.skipif(not hasattr(os, "sched_setaffinity")
                                 or len(os.sched_getaffinity(0)) < 3, reason="needs 3 cores")


def _stream(pin: str, steps: int = 90):
    a = _parse([*SMALL, "--pin-lanes", pin])
    venv = tp.make_vec_env(a)
    rng = np.random.default_rng(1)
    try:
        out = [venv.reset()]
        for _ in range(steps):  # crosses two rollout ends (n_steps 40)
            out += venv.step(rng.uniform(-1, 1, (venv.num_envs, 3)).astype(np.float32))[:3]
    finally:
        venv.close()
    return out


@needs_cores
@pytest.mark.parametrize("pin", ["lanes", "all"])
def test_pinned_lanes_give_the_same_numbers(pin):
    for want, got in zip(_stream("off"), _stream(pin), strict=True):
        np.testing.assert_array_equal(want, got)


@needs_cores
@pytest.mark.parametrize("pin", ["off", "lanes", "all"])
def test_pinned_lanes_run_where_they_should(pin):
    allowed = os.sched_getaffinity(0)
    cores = sorted(allowed)
    a = _parse([*SMALL, "--pin-lanes", pin])
    venv = tp.make_vec_env(a)
    lanes = venv.lanes
    act = np.zeros((venv.num_envs, 3), np.float32)
    try:
        venv.reset()
        for wid, p in enumerate(lanes.procs):
            assert os.sched_getaffinity(p.pid) == ({cores[wid]} if pin != "off" else allowed)
        for _ in range(a.n_steps - 1):
            venv.step(act)
        # inside a rollout: the main thread is off the workers' cores, other threads are not held
        inside = set(cores[2:]) if pin == "all" else allowed
        assert os.sched_getaffinity(0) == inside
        born, stop = threading.Event(), threading.Event()
        late = threading.Thread(target=lambda: (born.set(), stop.wait(30)), daemon=True)
        late.start()  # a thread made inside the rollout (a torch pool thread, say) inherits the pin
        born.wait(5)
        assert os.sched_getaffinity(late.native_id) == inside
        venv.step(act)  # the rollout's last decision: the PPO update may use every core
        assert os.sched_getaffinity(late.native_id) == allowed
        for tid in os.listdir("/proc/self/task"):
            assert os.sched_getaffinity(int(tid)) == allowed
        stop.set()
        venv.step(act)
        assert os.sched_getaffinity(0) == (set(cores[2:]) if pin == "all" else allowed)
    finally:
        venv.close()
    assert os.sched_getaffinity(0) == allowed


@needs_cores
def test_pinning_is_skipped_without_a_core_per_process(capfd):
    allowed = os.sched_getaffinity(0)
    os.sched_setaffinity(0, set(sorted(allowed)[:2]))  # 2 workers and the trainer need 3
    try:
        a = _parse([*SMALL, "--pin-lanes", "all"])
        venv = tp.make_vec_env(a)
        try:
            venv.reset()
            assert all(os.sched_getaffinity(p.pid) == os.sched_getaffinity(0)
                       for p in venv.lanes.procs)
            venv.step(np.zeros((venv.num_envs, 3), np.float32))
            assert os.sched_getaffinity(0) == set(sorted(allowed)[:2])
        finally:
            venv.close()
    finally:
        os.sched_setaffinity(0, allowed)
    assert "not pinned" in capfd.readouterr().out
