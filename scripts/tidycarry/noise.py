"""Exploration noise of train_ppo.py (--std-set, --std-max): the standard deviation of each
action, set once at start and held below a cap while training."""

from __future__ import annotations

import math

ACTION_NAMES = ("forward", "left", "turn")


STD_RANGE = (1e-3, 100.0)  # standard deviations the flags accept (float32 keeps them > 0, finite)


def std_args(a) -> tuple[list[float] | None, float | None]:
    """(--std-set as three standard deviations, --std-max), None when not given. Refuses bad
    values."""
    lo, hi = STD_RANGE
    spec, cap = getattr(a, "std_set", ""), getattr(a, "std_max", None)
    stds = None
    if spec:
        try:
            stds = [float(x) for x in str(spec).split(",")]
        except ValueError:
            stds = []
        if len(stds) != 3 or not all(lo <= x <= hi for x in stds):
            raise SystemExit(f"--std-set must be F,L,T: three standard deviations in [{lo:g}, "
                             f"{hi:g}], got {spec!r}")
    if cap is not None and not lo <= cap <= hi:
        raise SystemExit(f"--std-max must be a standard deviation in [{lo:g}, {hi:g}], got {cap}")
    return stds, cap


def clamp_std(policy, cap: float | None) -> None:
    """--std-max: every standard deviation of `policy` at or below `cap` (the mean is untouched)."""
    if cap is None:
        return
    import torch

    with torch.no_grad():
        policy.log_std.clamp_(max=math.log(cap))


def apply_std_args(model, a) -> None:
    """At start, after any warm start: --std-set, then --std-max."""
    import torch

    stds, cap = std_args(a)
    if stds is not None:
        log_std = model.policy.log_std
        with torch.no_grad():
            log_std.copy_(torch.log(torch.as_tensor(stds, dtype=log_std.dtype)))
    clamp_std(model.policy, cap)


def std_bounded(cls, cap: float):
    """`cls` (PPO or GuessPPO) that holds the noise at or below `cap` (--std-max). Two clamps:
    - after train(): the end of the whole update (GuessPPO runs its guess phase inside train()),
      so the lanes never act with more noise than `cap`;
    - at the start of the guess phase: the phase takes the policy as it finds it as the reference
      its clone term holds, so the reference must already be inside the cap.
    Only the training loop changes; saved models are plain."""

    class StdBounded(cls):
        def train(self) -> None:
            super().train()
            clamp_std(self.policy, cap)

        def train_guess(self) -> dict:  # GuessPPO only: called inside train(), after the update
            clamp_std(self.policy, cap)
            return super().train_guess()

    return StdBounded
