"""Private per-end rewards (PairEnv.end_bonus_fn -> info["end_bonus"] -> RobotVecEnv / PoolLaneEnv)."""
import sys
from pathlib import Path
from types import SimpleNamespace

import gymnasium as gym
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "carry3d"))


class EveryK:
    """Pays (a, b) on every k-th env decision (a stand-in for the waypoint bonus)."""

    def __init__(self, k=5, a=2.0, b=0.5):
        self.k, self.n, self.pay = k, 0, np.array([a, b])

    def __call__(self, scene, t):
        self.n += 1
        return self.pay if self.n % self.k == 0 else None


def _pair(seed, bonus):
    from sb3_pair import PairEnv

    env = PairEnv(seed, 4.8, 0.25, 1.0, task="postfloor", route_progress=True, trip_progress=True)
    if bonus:
        env.end_bonus_fn = EveryK()
    return env


def _factory(seed, bonus):
    return lambda: _pair(seed, bonus)


def test_pair_env_reports_end_bonus_only_when_paid_and_keeps_team_reward():
    plain, paid = _pair(11, False), _pair(11, True)
    plain.reset(), paid.reset()
    for d in range(1, 16):
        a = np.zeros((2, 3), np.float32)
        _, r0, *_, i0 = plain.step(a)
        _, r1, *_, i1 = paid.step(a)
        assert r0 == r1  # the shared team reward is unchanged
        if d % 5 == 0:
            np.testing.assert_array_equal(i1["end_bonus"], [2.0, 0.5])
        else:
            assert "end_bonus" not in i1 and i1 == i0


def test_robot_vec_env_adds_each_end_its_own_bonus():
    from sb3_pair import RobotVecEnv
    from stable_baselines3.common.vec_env import DummyVecEnv

    plain = RobotVecEnv(DummyVecEnv([_factory(21, False), _factory(22, False)]))
    paid = RobotVecEnv(DummyVecEnv([_factory(21, True), _factory(22, True)]))
    plain.reset(), paid.reset()
    for d in range(1, 11):
        a = np.zeros((4, 3), np.float32)
        plain.step_async(a), paid.step_async(a)
        _, r0, _, _ = plain.step_wait()
        _, r1, _, infos = paid.step_wait()
        extra = np.tile([2.0, 0.5], 2) if d % 5 == 0 else np.zeros(4)
        np.testing.assert_allclose(r1 - r0, extra, atol=1e-12)
        if d % 5 == 0:
            assert [i["end_bonus"] for i in infos] == [2.0, 0.5, 2.0, 0.5]


def test_shared_memory_lanes_carry_end_bonus_exactly():
    from shm_vec_env import ShmSubprocVecEnv
    from stable_baselines3.common.vec_env import SubprocVecEnv

    ref = SubprocVecEnv([_factory(31, True), _factory(32, True)])
    fast = ShmSubprocVecEnv([_factory(31, True), _factory(32, True)])
    try:
        ref.reset(), fast.reset()
        for _ in range(12):
            a = np.zeros((2, 2, 3), np.float32)
            ref.step_async(a), fast.step_async(a)
            o0, r0, d0, i0 = ref.step_wait()
            o1, r1, d1, i1 = fast.step_wait()
            np.testing.assert_array_equal(o0, o1)
            np.testing.assert_array_equal(r0, r1)
            assert [sorted(x) for x in i0] == [sorted(x) for x in i1]
            for x, y in zip(i0, i1):
                if "end_bonus" in x:
                    np.testing.assert_array_equal(x["end_bonus"], y["end_bonus"])
    finally:
        ref.close(), fast.close()


def test_pool_lane_gives_the_learner_only_its_own_share():
    from sb3_pool import PoolLaneEnv

    class FakePair:
        action_hold = 1
        observation_space = gym.spaces.Box(-1, 1, (2, 480), np.float32)

        def step(self, acts):
            return np.zeros((2, 480), np.float32), 1.0, False, False, {"end_bonus": np.array([3.0, 4.0])}

    agent = SimpleNamespace(action_hold=1, lookahead=False, post_goal_frame=False)
    env = PoolLaneEnv(FakePair(), 0, ["fake"], [agent])
    env.partner_action = lambda: np.zeros(3, np.float32)
    env._pair_obs = np.zeros((2, 480), np.float32)
    for learner, want in ((0, 4.0), (1, 5.0)):
        env.learner = learner
        _, r, term, trunc, info = env.step(np.zeros(3, np.float32))
        assert r == want and info == {} and not (term or trunc)
