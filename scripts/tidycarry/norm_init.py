"""--reader-norm-init STEPS of train_ppo.py: measured normalizer statistics for the inputs a warm
start adds.

Why: a warm start into a wider Reader layout (warm.py) gives the added inputs mean 0 / var 1 but
keeps the source's sample count (about 2.4e7 after a long run). The running statistics then hardly
move: after 16M steps the added channels' variance is still 0.6-0.8, while the true variance of the
wrist channels is 0.0002-0.04, so the Reader reaches the network at 2-25% of unit scale.

What it does, after the warm start and before the first rollout: the warm-started policy acts in
lanes of its own for at least STEPS robot steps (PPO transitions, the unit of --robot-steps; whole
vec steps, so up to one vec step more), no update, and the added inputs (those the source's
normalizer did not have) get the mean and variance of what it saw. Inherited inputs, every count
and the reward statistics stay as the warm start left them. An added input whose measured variance
is below MIN_VAR (it did not move) keeps mean 0 / var 1 and is listed in the log.

The acting: stochastic, like the training lanes: mean action + standard deviation x a normal draw,
clipped to [-1, 1]; the draws come from a generator of its own (`init_rng`: the run seed with
NORM_TAG as SeedSequence spawn key, like guess.SHUFFLE_TAG). The lanes are `Lane` objects built in
the trainer's process with the run's arguments (the same partner set, scenes and seeds as the
training lanes, which are separate objects in their worker processes and are not touched); since
the warm start gives added inputs zero weights, the actions do not depend on them. Loading pool
partners runs SB3's set_random_seed (python, numpy and torch global generators), so the global
generator states are saved before and restored after: training draws the same numbers it would
have drawn without this step. The training normalizer is only read (normalize_obs) until the
added inputs are set.
"""

from __future__ import annotations

import json
import random
from contextlib import contextmanager
from pathlib import Path

import numpy as np
from lanes import Lane, lane_kind, lane_partners, load_pool
from reader import TOUCH_DIM

from who_leads.envs.tidycarry.obs import OBS_DIM

NORM_TAG = 0x6e6f726d  # "norm" in ASCII
MIN_VAR = 1e-6  # below this an added input is taken as not measured (mean 0 / var 1 kept)


def init_rng(seed: int) -> np.random.Generator:
    """The action-noise generator of the init with this run seed: key [seed, 0, 0, 0, NORM_TAG],
    which no lane, scene, env or guess generator starts from (see guess.SHUFFLE_TAG)."""
    return np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(NORM_TAG,)))


def added_channels(warm: dict) -> np.ndarray:
    """Inputs of this run the source's normalizer did not have (sorted indices)."""
    return np.setdiff1d(np.arange(warm["n_new"]), warm["imap"])


def check(args, warm: dict | None) -> None:
    """Refuse --reader-norm-init without a warm start that adds inputs."""
    steps = getattr(args, "reader_norm_init", 0)
    if steps < 0:
        raise SystemExit(f"--reader-norm-init must be >= 0 robot steps, got {steps}")
    if not steps:
        return
    if warm is None:
        raise SystemExit("--reader-norm-init needs a warm start (--init-from)")
    if not len(added_channels(warm)):
        raise SystemExit("--reader-norm-init: the warm start adds no inputs (this run's Reader "
                         "layout is the source's); nothing to initialise")


def groups(args, idx: np.ndarray) -> dict[str, np.ndarray]:
    """The added inputs by group: "reader" (short windows), "reader_long" (long windows)."""
    cut = OBS_DIM + 1 + int(args.reader or 0) * TOUCH_DIM
    return {"reader": idx[idx < cut], "reader_long": idx[idx >= cut]}


@contextmanager
def global_rng_kept():
    """Restore the python, numpy and torch global generator states on exit; with CUDA available
    also every CUDA device's (torch.manual_seed, e.g. from loading a pool partner, seeds them
    too)."""
    import torch

    py, np_state, th = random.getstate(), np.random.get_state(), torch.get_rng_state()
    cuda = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    try:
        yield
    finally:
        random.setstate(py)
        np.random.set_state(np_state)
        torch.set_rng_state(th)
        if cuda is not None:
            torch.cuda.set_rng_state_all(cuda)


def act_stats(policy, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(mean action, standard deviation) of `policy` on normalized inputs `x`, as NumPy arrays;
    the inputs go to the policy's device (SB3 may have put it on a GPU)."""
    import torch

    with torch.no_grad():
        dist = policy.get_distribution(torch.as_tensor(x, dtype=torch.float32,
                                                       device=policy.device))
        return dist.distribution.mean.cpu().numpy(), dist.distribution.stddev.cpu().numpy()


def collect(args, policy, normalize, steps: int) -> np.ndarray:
    """Raw learner inputs (rows, n_inputs) of at least `steps` PPO transitions with `policy`
    acting (see module doc) on inputs normalized by `normalize`."""
    pool = load_pool(args) if any(lane_kind(args, i) == "pool" for i in range(args.lanes)) \
        else None
    lanes = [Lane(args, i, lane_partners(args, i, pool)) for i in range(args.lanes)]
    rng = init_rng(args.seed)
    obs = [ln.reset() for ln in lanes]
    rows, n = [], 0
    while n < steps:
        batch = np.concatenate(obs)
        rows.append(batch)
        n += len(batch)
        mean, std = act_stats(policy, normalize(batch))
        act = np.clip(mean + std * rng.standard_normal(mean.shape), -1.0, 1.0).astype(np.float32)
        cut = np.cumsum([0] + [len(o) for o in obs])
        obs = [ln.step(act[cut[i]:cut[i + 1]])[0] for i, ln in enumerate(lanes)]
    return np.concatenate(rows)


def init_added_channels(args, model, venv, warm: dict, out: Path | None = None) -> dict:
    """--reader-norm-init: set the mean and variance of the added inputs of `venv` (the training
    VecNormalize) from a collection of args.reader_norm_init PPO transitions. Returns the report
    (also printed and written to OUT/reader_norm_init.json)."""
    idx = added_channels(warm)
    rms = venv.obs_rms
    with global_rng_kept():
        data = collect(args, model.policy, venv.normalize_obs, args.reader_norm_init)
    x = data[:, idx].astype(np.float64)
    mean, var = x.mean(axis=0), x.var(axis=0)
    ok = var >= MIN_VAR
    before = {"mean": rms.mean[idx].tolist(), "var": rms.var[idx].tolist()}
    rms.mean[idx[ok]], rms.var[idx[ok]] = mean[ok], var[ok]
    report = {"steps": int(len(data)), "count_kept": float(rms.count), "added": idx.tolist(),
              "before": before, "mean": mean.tolist(), "var": var.tolist(),
              "not_measured": idx[~ok].tolist(), "groups": {}}
    pos = {int(c): k for k, c in enumerate(idx)}
    for name, cols in groups(args, idx).items():
        if len(cols):
            v = var[[pos[int(c)] for c in cols]]
            report["groups"][name] = {"inputs": len(cols), "var_mean": float(v.mean()),
                                      "var_min": float(v.min()), "var_max": float(v.max()),
                                      "var_median": float(np.median(v))}
    for name, g in report["groups"].items():
        print(f"reader-norm-init: {name}: {g['inputs']} added inputs, measured var mean "
              f"{g['var_mean']:.4g} (min {g['var_min']:.4g}, median {g['var_median']:.4g}, max "
              f"{g['var_max']:.4g}) over {report['steps']} robot steps; was 1", flush=True)
    if report["not_measured"]:
        print(f"reader-norm-init: inputs {report['not_measured']} did not vary (var < {MIN_VAR}); "
              "kept at mean 0 / var 1", flush=True)
    if out is not None:
        (Path(out) / "reader_norm_init.json").write_text(json.dumps(report, indent=1))
    return report
