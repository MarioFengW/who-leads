"""Physics of the shared carry env: resting load, careful carry, tug-of-war, sideways tug,
random-policy survival. Run on an empty arena so only the wrists can end an episode."""

import numpy as np
import pytest

from who_leads.envs.tidycarry.env import TidyCarryEnv
from who_leads.envs.tidycarry.params import TWIST_MODES, Params
from who_leads.envs.tidycarry.scene import Scene

OPEN = Scene("T1", None, (14.0, 10.0), (), (), (7.0, 5.0), 0.0, (1.5, 1.5), 45.0)
DT = Params().decision_dt


def bar_motion(vx, vy, turn):
    """Both robots ask for the same bar motion (bar frame of robot 0). Robot 1's bar frame is
    turned by pi, so its linear part flips sign; the turn rate is the same."""
    return np.array([[vx, vy, turn], [-vx, -vy, turn]])


def run(mode, actions):
    """Run until the actions run out or the episode ends. Returns (outcome, end time, peak |F|,
    peak |M|) over both wrists."""
    env = TidyCarryEnv("T1", Params(twist_mode=mode))
    env.reset(scene=OPEN)
    peak = np.zeros(2)
    for a in actions:
        _, _, terminated, truncated, info = env.step(a)
        peak = np.maximum(peak, info["peak_wrench_norm"].max(axis=0))
        if terminated or truncated:
            return env.outcome, info["time"], *peak
    return env.outcome, None, *peak


def careful_carry(mode, sideways=False):
    """Speed ramps 0 -> cap over 1 s, cruises 2 s, ramps to 0 over 1 s, holds 0.5 s; then an
    in-place 45 degree turn (yaw rate ramps 0 -> 0.3 rad/s over 1 s, cruises, ramps down over
    1 s); then holds 0.5 s."""
    seq = []
    for t in np.arange(0, 4.5, DT):
        s = max(0.0, min(t, 1.0, 4.0 - t))
        seq.append(bar_motion(0, s, 0) if sideways else bar_motion(s, 0, 0))
    turn = 0.3 / Params(twist_mode=mode).yaw_rate_cap
    total = 0.785 / 0.3 + 1.0  # ramp up + cruise + ramp down
    for t in np.arange(0, total, DT):
        seq.append(bar_motion(0, 0, turn * max(0.0, min(1.0, t, total - t))))
    return seq + [bar_motion(0, 0, 0)] * 12


@pytest.mark.parametrize("mode", TWIST_MODES)
def test_resting_wrench_is_half_the_bar_weight(mode):
    p = Params(twist_mode=mode)
    env = TidyCarryEnv("T1", p)
    _, info = env.reset(scene=OPEN)
    for _ in range(50):  # 2 s
        _, _, terminated, _, info = env.step(np.zeros((2, 3)))
        assert not terminated
    half_weight = p.bar_mass * p.gravity / 2
    w = info["wrench"]
    np.testing.assert_allclose(w[:, 2], half_weight, rtol=0.01)  # wrist holds the bar up
    assert np.abs(w[:, :2]).max() < 0.05
    assert np.abs(w[:, 3:]).max() < 0.01
    assert abs(info["bar_pos"][2] - p.grasp_height) < 0.005


@pytest.mark.parametrize("mode", TWIST_MODES)
@pytest.mark.parametrize("sideways", [False, True])
def test_careful_carry_never_detaches(mode, sideways):
    outcome, _, peak_f, peak_m = run(mode, careful_carry(mode, sideways))
    p = Params()
    assert outcome is None
    assert peak_f < 0.8 * p.detach_force
    assert peak_m < 0.8 * p.detach_moment


@pytest.mark.parametrize("mode", ["rigid", "free_yaw"])
def test_careful_carry_moves_and_turns_the_bar(mode):
    env = TidyCarryEnv("T1", Params(twist_mode=mode))
    env.reset(scene=OPEN)
    for a in careful_carry(mode):
        _, _, _, _, info = env.step(a)
    np.testing.assert_allclose(info["bar_pos"][:2], (8.5, 5.0), atol=0.01)  # 1.5 m along the bar
    assert info["bar_yaw"] == pytest.approx(0.785, abs=0.01)


@pytest.mark.parametrize("mode", TWIST_MODES)
def test_tug_of_war_detaches_by_force(mode):
    # both ends drive apart along the bar at 0.3 m/s for 1 s
    tug = [np.array([[-0.6, 0, 0], [-0.6, 0, 0]])] * 25 + [np.zeros((2, 3))] * 12
    outcome, t_end, peak_f, peak_m = run(mode, tug)
    assert outcome == "detach"
    assert t_end < 1.0
    assert peak_f > Params().detach_force
    assert peak_m < Params().detach_moment


def test_sideways_tug_per_twist_mode():
    """Robot 1 drives sideways at 0.3 m/s for 1 s while robot 0 holds still. The 10x-stiff wrist
    detaches by moment; the "rigid" mode's 1x wrist does not (the spec's known trade-off);
    free_yaw is reported, not asserted."""
    side = [np.array([[0, 0, 0], [0, 0.6, 0]])] * 25 + [np.zeros((2, 3))] * 12
    results = {mode: run(mode, side) for mode in TWIST_MODES}
    print({m: (o, t, round(f, 1), round(mm, 2)) for m, (o, t, f, mm) in results.items()})
    assert results["stiff"][0] == "detach"
    assert results["stiff"][3] > Params().detach_moment
    assert results["rigid"][0] is None


def random_survival(mode, decisions=1500, std=1.0, seed=0):
    """Mean decisions per episode under random actions N(0, std) clipped to [-1, 1]."""
    env = TidyCarryEnv("T1", Params(twist_mode=mode))
    rng = np.random.default_rng(seed)
    env.reset(scene=OPEN)
    lengths, n = [], 0
    for _ in range(decisions):
        _, _, terminated, truncated, _ = env.step(np.clip(rng.normal(0, std, (2, 3)), -1, 1))
        n += 1
        if terminated or truncated:
            lengths.append(n)
            n = 0
            env.reset(scene=OPEN)
    return float(np.mean(lengths)) if lengths else float(decisions)


def test_random_policy_survival_per_twist_mode():
    survival = {mode: random_survival(mode) for mode in TWIST_MODES}
    print("mean decisions before an episode ends, random actions:", survival)
    # the stiff wrist detaches on almost any turn, so it ends far sooner than the other two
    assert survival["stiff"] < 0.5 * survival["rigid"]
    assert survival["stiff"] < 0.5 * survival["free_yaw"]
