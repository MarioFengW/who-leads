"""--r-axial (reward.Axial, who-leads PROPOSAL B6): a cost only for a tug of war along the bar;
and --r-goal-damp (reward.GoalDamp), B6's separate second change."""

import argparse
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from who_leads.envs.tidycarry.params import Params

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "tidycarry"))
import reward as rw  # noqa: E402
import train_ppo as tp  # noqa: E402

LIM2 = Params().detach_force ** 2


def _w(f0, f1, yaw=0.0, side0=0.0, side1=0.0):
    """wrench rows from in-line forces f0, f1 along u = (cos yaw, sin yaw) and sideways ones."""
    u = np.array((math.cos(yaw), math.sin(yaw)))
    n = np.array((-u[1], u[0]))
    w = np.zeros((2, 6))
    w[0, :2] = f0 * u + side0 * n
    w[1, :2] = f1 * u + side1 * n
    w[:, 2] = 9.4  # the weight share: vertical, never counted
    return w


@pytest.mark.parametrize("yaw", [0.0, 0.7, -2.5, math.pi])
def test_pulled_apart_or_pushed_together_costs_beyond_the_dead_zone(yaw):
    assert rw.axial_load(_w(-10.0, 10.0, yaw), yaw) == pytest.approx(100.0 - 16.0)  # apart
    assert rw.axial_load(_w(10.0, -10.0, yaw), yaw) == pytest.approx(84.0)  # together
    assert rw.axial_load(_w(-4.0, 4.0, yaw), yaw) == pytest.approx(0.0, abs=1e-9)  # dead zone
    assert rw.axial_load(_w(-2.0, 8.0, yaw), yaw) == pytest.approx(0.0, abs=1e-9)  # 16 exactly
    assert rw.axial_load(_w(-5.0, 5.0, yaw), yaw) == pytest.approx(9.0)
    # the axis sign does not matter
    assert rw.axial_load(_w(-10.0, 10.0, yaw), yaw + math.pi) == pytest.approx(84.0)


@pytest.mark.parametrize("yaw", [0.0, 1.1])
def test_leading_and_turning_are_free(yaw):
    assert rw.axial_load(_w(12.0, 12.0, yaw), yaw) == 0.0  # both carry it the same way
    assert rw.axial_load(_w(15.0, 0.0, yaw), yaw) == 0.0  # one leads, the other is slack
    assert rw.axial_load(_w(0.0, 0.0, yaw, 15.0, -15.0), yaw) == pytest.approx(0.0, abs=1e-9)
    assert rw.axial_load(_w(0.0, 0.0, yaw, 20.0, 20.0), yaw) == pytest.approx(0.0, abs=1e-9)
    # sideways forces do not change the in-line cost
    assert rw.axial_load(_w(-10.0, 10.0, yaw, 18.0, -18.0), yaw) == pytest.approx(84.0)


class _Env:
    def __init__(self, yaw):
        self.yaw = yaw

    def bar_yaw(self):
        return self.yaw


def test_axial_cost_scale_total_and_reset():
    a = argparse.Namespace(r_axial=2.0)
    ax = rw.Axial(a, Params())
    r = ax(_Env(0.3), {"wrench": _w(-10.0, 10.0, 0.3)})
    assert r == pytest.approx(-2.0 * 84.0 / 22.0**2) and LIM2 == 22.0**2
    r2 = ax(_Env(0.3), {"wrench": _w(-10.0, 10.0, 0.3)}, scale=0.5)
    assert r2 == pytest.approx(r / 2)
    assert ax(_Env(0.3), {"wrench": _w(5.0, 5.0, 0.3)}) == 0.0
    assert ax.total == pytest.approx(r + r2)
    ax.reset()
    assert ax.total == 0.0


def test_goal_damp_only_near_the_goal():
    gd = rw.GoalDamp(argparse.Namespace(r_goal_damp=0.5))
    assert gd.radius == rw.GOAL_DAMP_RADIUS == 0.35
    near = {"goal_distance": 0.2, "bar_lin_vel": np.array((0.3, 0.4, 0.1))}
    far = {"goal_distance": 0.35, "bar_lin_vel": np.array((0.3, 0.4, 0.0))}
    assert gd(near) == pytest.approx(-0.25) and gd(far) == 0.0
    assert gd(near, scale=0.2) == pytest.approx(-0.05)
    assert gd.total == pytest.approx(-0.30)
    gd2 = rw.GoalDamp(argparse.Namespace(r_goal_damp=1.0, goal_damp_radius=1.0))
    assert gd2(far) == pytest.approx(-0.5)


# --- train_ppo: flags, lanes, records ----------------------------------------------------------


def _parse(argv):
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


def _stream(a, lane, steps):
    ln = tp.Lane(a, lane, tp.lane_partners(a, lane, None))
    rng = np.random.default_rng(lane)
    seats = 1 if ln.partners else 2
    out = [ln.reset()]
    for _ in range(steps):
        out.append(ln.step(rng.uniform(-1, 1, (seats, 3)).astype(np.float32)))
    return out


NEW = ("r_axial", "r_goal_damp", "goal_damp_radius")


@pytest.mark.parametrize("flag,key", [(["--r-axial", "3.0"], "axial"),
                                      (["--r-goal-damp", "2.0", "--goal-damp-radius", "1.5"],
                                       "goal_damp")])
@pytest.mark.parametrize("extra", [[], ["--scripted", "firm,easy", "--scripted-lanes", "1"]])
def test_off_is_the_old_lane_and_on_only_adds_its_cost(flag, key, extra):
    """Without the options (a namespace from before them) and with them at 0: the same stream
    (observations, rewards, ends, trip records, guess targets). With one on: the same
    observations, ends and trips; each reward lower by exactly its cost, summed in the trip
    record under its key."""
    base = ["--scenes", "T1,empty-short", "--lanes", "2", "--seed", "4", "--contact-ends", *extra]
    plain = _parse(base)
    for k in NEW:
        delattr(plain, k)
    steps = 1500 if extra else 400  # a scripted partner holds the trip together longer
    ref = _stream(plain, 0, steps)
    zero = _stream(_parse(base + ["--r-axial", "0", "--r-goal-damp", "0"]), 0,
                   steps)
    on = _stream(_parse(base + flag), 0, steps)
    trips, paid, costly = 0, 0.0, 0
    assert np.array_equal(ref[0], zero[0]) and np.array_equal(ref[0], on[0])
    for x, y, z in zip(ref[1:], zero[1:], on[1:], strict=True):
        for k in (0, 5, 6):  # obs, final obs, guess targets
            assert (x[k] is None and y[k] is None and z[k] is None) or (
                np.array_equal(x[k], y[k]) and np.array_equal(x[k], z[k]))
        assert x[1] == y[1] and x[2:5] == y[2:5]
        assert x[2:4] == z[2:4]
        diff = z[1] - x[1]
        assert diff <= 1e-12
        costly += diff < -1e-12
        paid += diff
        if x[4] is not None:
            trips += 1
            assert "axial" not in x[4] and "goal_damp" not in x[4]
            assert {k: v for k, v in z[4].items() if k != key} == x[4]
            assert z[4][key] == pytest.approx(paid, abs=1e-9)
            paid = 0.0
    assert trips >= 1
    if key == "axial":
        assert costly > 0  # random actions do tug the bar


@pytest.mark.parametrize("bad", [["--r-axial", "-1"], ["--r-axial", "nan"],
                                 ["--r-goal-damp", "-0.1"], ["--r-goal-damp", "inf"],
                                 ["--goal-damp-radius", "0"], ["--goal-damp-radius", "nan"]])
def test_bad_settings_refused(bad):
    with pytest.raises(SystemExit, match="axial|damp"):
        tp.check_axial_args(_parse(bad))
    with pytest.raises(SystemExit, match="axial|damp"):
        tp.check_partner_args(_parse(bad))


def test_defaults_are_off():
    a = _parse([])
    assert a.r_axial == 0.0 and a.r_goal_damp == 0.0 and a.goal_damp_radius == 0.35
    tp.check_axial_args(a)


def test_training_with_axial_and_damp_logs_them(tmp_path):
    out = tmp_path / "run"
    subprocess.run([sys.executable, str(Path(tp.__file__)), "--output-dir", str(out), "--lanes",
                    "2", "--scenes", "empty-short", "--n-steps", "64", "--batch-size", "96",
                    "--epochs", "1", "--eval-n", "1", "--robot-steps", "384", "--log-every", "96",
                    "--seed", "1", "--torch-threads", "1", "--workers", "1", "--contact-ends",
                    "--r-axial", "0.5", "--r-goal-damp", "0.1"], check=True, capture_output=True)
    rows = [json.loads(x) for x in (out / "outcomes.jsonl").read_text().splitlines()]
    assert rows and all("axial_mean" in r and "goal_damp_mean" in r for r in rows)
    cfg = json.loads((out / "cmd.txt").read_text().split("\n", 1)[1])
    assert cfg["r_axial"] == 0.5 and cfg["r_goal_damp"] == 0.1 and cfg["goal_damp_radius"] == 0.35
