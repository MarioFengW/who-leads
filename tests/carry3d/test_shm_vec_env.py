"""ShmSubprocVecEnv (scripts/carry3d/shm_vec_env.py) returns exactly what SB3's SubprocVecEnv returns."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "carry3d"))


def _same(x, y):
    if type(x) is not type(y):
        return False
    if isinstance(x, np.ndarray):
        return x.dtype == y.dtype and x.shape == y.shape and np.array_equal(x, y)
    if isinstance(x, dict):
        return list(x) == list(y) and all(_same(x[k], y[k]) for k in x)
    if isinstance(x, (list, tuple)):
        return len(x) == len(y) and all(_same(a, b) for a, b in zip(x, y))
    return x == y


def _make(i):
    from sb3_pair import PairEnv

    return lambda: PairEnv(70 + i, 4.8, 0.25, 1.0, task="onepost", route_progress=True, trip_progress=True,
                           route_margin=0.70, hold_steps=4)


def test_shm_steps_match_subproc_bitwise():
    from shm_vec_env import ShmSubprocVecEnv
    from stable_baselines3.common.vec_env import SubprocVecEnv

    ref, fast = SubprocVecEnv([_make(i) for i in range(2)]), ShmSubprocVecEnv([_make(i) for i in range(2)])
    try:
        assert _same(ref.reset(), fast.reset())
        rng = np.random.default_rng(0)
        held = rng.uniform(-1.3, 1.3, (2, 2, 3)).astype(np.float32)
        ends = 0
        for t in range(240):
            if t % 20 == 0:  # held pushes end episodes (collision / detach), so the pickled reply path runs too
                held = rng.uniform(-1.3, 1.3, (2, 2, 3)).astype(np.float32)
            for v in (ref, fast):
                v.step_async(held)
            a, b = ref.step_wait(), fast.step_wait()
            assert all(_same(x, y) for x, y in zip(a, b)), f"step {t} differs"
            assert _same(ref.reset_infos, fast.reset_infos)
            ends += int(a[2].sum())
        # a float64 action goes through SB3's pickled step (no cast into the float32 block)
        for v in (ref, fast):
            v.step_async(held.astype(np.float64))
        assert all(_same(x, y) for x, y in zip(ref.step_wait(), fast.step_wait()))
        assert _same(ref.env_method("current_blocked_share"), fast.env_method("current_blocked_share"))
        assert ends > 0 and fast.fast_replies > 0 and fast.full_replies > 0
    finally:
        ref.close()
        fast.close()
