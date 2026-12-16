"""Run sb3_pair.py unchanged, with wall-clock timers around the main process's phases.

usage: python scripts/carry3d/bench/bench_train.py <sb3_pair.py arguments>
Writes <output-dir>/phase_times.json: seconds in PPO.collect_rollouts (all experience collection), in
SubprocVecEnv.step_wait (the main process waiting for the lanes, incl. receiving their results),
SubprocVecEnv.step_async (sending actions), the policy's forward pass during collection, VecNormalize
work, and PPO.train (the network update). The timers add a few perf_counter calls per decision.
"""
import atexit
import os
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts" / "carry3d"))

from stable_baselines3 import PPO  # noqa: E402
from stable_baselines3.common.policies import ActorCriticPolicy  # noqa: E402
from stable_baselines3.common.vec_env import SubprocVecEnv, VecNormalize  # noqa: E402

T = defaultdict(float)
N = defaultdict(int)


def timed(cls, name, key):
    orig = getattr(cls, name)

    def wrapper(*args, **kwargs):
        t = time.perf_counter()
        try:
            return orig(*args, **kwargs)
        finally:
            T[key] += time.perf_counter() - t
            N[key] += 1

    setattr(cls, name, wrapper)


timed(SubprocVecEnv, "step_wait", "lanes_wait")
timed(SubprocVecEnv, "step_async", "lanes_send")
timed(PPO, "collect_rollouts", "collect")
timed(PPO, "train", "update")
timed(ActorCriticPolicy, "forward", "policy_forward")
timed(VecNormalize, "step_wait", "vecnorm_step_wait_total")  # includes lanes_wait
START = time.perf_counter()
PID = int(os.environ.setdefault("BENCH_TRAIN_PID", str(os.getpid())))  # children inherit it


def dump():
    if os.getpid() != PID:  # forkserver children import this module too
        return
    out = Path(sys.argv[sys.argv.index("--output-dir") + 1])
    out.mkdir(parents=True, exist_ok=True)
    (out / "phase_times.json").write_text(json.dumps(
        {"seconds": dict(T), "calls": dict(N), "wall": time.perf_counter() - START}, indent=1) + "\n")


atexit.register(dump)
if __name__ == "__main__":
    import sb3_pair

    sys.argv = [str(ROOT / "scripts" / "carry3d" / "sb3_pair.py")] + sys.argv[1:]
    sb3_pair.main()
