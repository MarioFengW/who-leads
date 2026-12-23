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


def correlate(model, rho: float, share: float = 0.0) -> None:
    """--noise-rho R (t148-next): the lanes' action noise becomes correlated in time. Each lane
    row keeps a unit-variance noise e that moves as e <- R e + sqrt(1 - R^2) z (z fresh normal
    draws), and the sampled action is mean + std * e. One decision is 0.04 s, so R = 0.96 holds a
    push for about a second. Each single action is still drawn from the same normal distribution
    the update assumes; only successive draws are related (Hollenstein et al., "Colored Noise in
    PPO", AAAI 2024, do this with another noise colour). Training loop only: saved models are
    plain, and mean-action evaluation is unchanged.
    --noise-share S (0-1, plain self-play runs only): the two robots of a lane (rows 2i, 2i+1)
    get the same push on the bar to the share S: robot 1's fresh draw becomes S * (robot 0's
    draw seen from robot 1's frame: forward and left flip, turn stays) + sqrt(1 - S^2) * its
    own. Independent noise of a useful size pulls the two wrists apart (grip lost); a shared
    push moves the pair together. Nothing is shared at test time."""
    import math

    import torch

    dist = model.policy.action_dist
    state = {"e": None}
    keep = math.sqrt(1.0 - rho * rho)
    own = math.sqrt(1.0 - share * share)
    flip = torch.tensor((-1.0, -1.0, 1.0))

    def sample():
        d = dist.distribution
        z = torch.randn_like(d.mean)
        if share > 0 and z.shape[0] % 2 == 0:
            z[1::2] = share * z[0::2] * flip + own * z[1::2]
        e = state["e"]
        e = z if e is None or e.shape != z.shape else rho * e + keep * z
        state["e"] = e
        return d.mean + d.stddev * e

    dist.sample = sample


def scale_head(model, factors) -> None:
    """--head-scale F,L,T (t148-next): multiply the action head's output (forward, left, turn) by
    these factors once, after a warm start. The trained robots' mean outputs sit far outside the
    +-1 the env clips to (forward 3-6, left 14-21 in the three-task runs), so noise of any usable
    size never changes the executed action; scaling them back (0.25,0.07,1 keeps most of the
    driving) puts the means where noise explores again."""
    import torch

    f = torch.as_tensor([float(x) for x in factors], dtype=model.policy.action_net.weight.dtype)
    with torch.no_grad():
        model.policy.action_net.weight.mul_(f[:, None])
        model.policy.action_net.bias.mul_(f)
