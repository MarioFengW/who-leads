"""Single-process env micro-benchmark: time per PairEnv decision (plain75 One-Post recipe).

usage: python scripts/carry3d/bench/bench_env.py [--decisions 3000] [--profile]
Run with COCARRY_FAST=0 for the numpy path. Prints decisions/s and robot-steps/s (2 per decision).
"""
import argparse
import cProfile
import pstats
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts" / "carry3d"))
sys.path.insert(0, str(ROOT / "tests" / "carry3d"))

import bitwise_harness as bh  # noqa: E402
import sb3_pair  # noqa: E402
try:
    from cocarry import _fastphys  # noqa: E402
except ImportError:  # code from before the speed work
    _fastphys = None


def run(decisions, seed=3):
    env = sb3_pair.PairEnv(seed, 4.8, 0.25, 1.0, **bh.PLAIN75)
    rng = np.random.default_rng(seed)
    obs, _ = env.reset()
    for t in range(decisions):
        a = bh.goal_tug_policy(obs, t, tug=False) + rng.normal(0, 0.3, (2, 3)).astype(np.float32)
        obs, r, term, trunc, info = env.step(a)
        if term or trunc:
            obs, _ = env.reset()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--decisions", type=int, default=3000)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--profile", action="store_true")
    a = p.parse_args()
    run(50)  # warm up (numba compile / cache load)
    print("fast engine:", _fastphys is not None and _fastphys.ENGINE is not None,
          _fastphys.DISABLED_REASON if _fastphys else "pre-speed code")
    if a.profile:
        prof = cProfile.Profile()
        prof.enable()
        run(a.decisions)
        prof.disable()
        pstats.Stats(prof).sort_stats("tottime").print_stats(25)
        return
    best = []
    for _ in range(a.repeats):
        t0 = time.perf_counter()
        run(a.decisions)
        best.append(time.perf_counter() - t0)
    dt = min(best) / a.decisions
    print(f"{dt * 1e3:.3f} ms/decision  {1 / dt:.0f} decisions/s  {2 / dt:.0f} robot-steps/s (one lane, "
          f"best of {a.repeats})")


if __name__ == "__main__":
    main()
