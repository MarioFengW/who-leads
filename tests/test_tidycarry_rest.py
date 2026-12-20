"""The stop at the goal: --r-rest (reward.Rest) and the scripted partner `parker` (partners.py)."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from who_leads.envs.tidycarry.env import TidyCarryEnv
from who_leads.envs.tidycarry.params import Params
from who_leads.envs.tidycarry.partners import (
    COMPLIANCE,
    PARK_BRAKE,
    PARK_SPOT,
    SLOW_RADIUS,
    Scripted,
)
from who_leads.envs.tidycarry.scene import Scene, test_scenes

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "tidycarry"))
import reward as rw  # noqa: E402
import train_ppo as tp  # noqa: E402
import val_suite as vs  # noqa: E402

CLEAR = Scene("T1", 5, (14.0, 10.0), (), (), (3.0, 5.0), 0.0, (9.0, 5.0), 45.0)
P = Params()
NEED = round(P.success_hold / P.decision_dt)  # 50


def _info(dist, speed, outcome=None):
    return {"goal_distance": dist, "bar_lin_vel": np.array((speed, 0.0, 0.0)), "outcome": outcome}


def _rest(c=0.1, speed=P.success_speed):
    return rw.Rest(argparse.Namespace(r_rest=c, rest_speed=speed), P)


# --- --r-rest -------------------------------------------------------------------------------------


def test_rest_pays_each_run_length_once_up_to_the_success_hold():
    """A run of rest decisions is paid C each up to NEED - 1; a longer stay without success pays
    nothing more; the NEED-th payment comes with the success decision, and nothing after it."""
    rest = _rest()
    assert rest.need == NEED == 50
    pay = [rest(_info(0.1, 0.01), P.success_radius) for _ in range(NEED + 30)]
    assert pay == [0.1] * (NEED - 1) + [0.0] * 31
    assert rest(_info(0.1, 0.01, "success"), P.success_radius) == 0.1
    assert rest(_info(0.1, 0.01, "success"), P.success_radius) == 0.0
    assert rest.total == pytest.approx(NEED * 0.1)


def test_a_faster_rest_speed_cannot_reach_the_cap_without_success():
    """--rest-speed 0.1 with the bar at 0.08 m/s (never stopped by the success rule, so the env's
    hold never moves): at most (NEED - 1) * C however long the stay."""
    rest = _rest(speed=0.1)
    pay = [rest(_info(0.1, 0.08), P.success_radius) for _ in range(3 * NEED)]
    assert sum(x > 0 for x in pay) == NEED - 1
    assert rest.total == pytest.approx((NEED - 1) * 0.1)


@pytest.mark.parametrize("info", [_info(P.success_radius + 1e-6, 0.0), _info(0.0, 0.0501),
                                  _info(0.0, 0.0, "detach"), _info(0.0, 0.0, "drop"),
                                  _info(0.0, 0.0, "collision"), _info(0.0, 0.0, "timeout")])
def test_rest_pays_nothing_outside_the_goal_moving_or_at_a_failure(info):
    rest = _rest()
    assert rest(info, P.success_radius) == 0.0 and rest.total == 0.0


def test_a_stricter_rest_speed_keeps_the_record_rule_on_the_success_decision():
    """--rest-speed 0.01: 20 rest decisions at 0.005 m/s, 29 at 0.04 (stopped for the env, not at
    rest here: the run resets), then success at 0.005: its run is 1, below the record 20, so the
    success decision pays nothing and the record stays 20."""
    rest = _rest(speed=0.01)
    pay = [rest(_info(0.1, 0.005), P.success_radius) for _ in range(20)]
    pay += [rest(_info(0.1, 0.04), P.success_radius) for _ in range(29)]
    assert pay == [0.1] * 20 + [0.0] * 29
    assert rest(_info(0.1, 0.005, "success"), P.success_radius) == 0.0
    assert rest.best == 20 and rest.run == 1 and rest.total == pytest.approx(20 * 0.1)


def test_a_timeout_decision_pays_nothing_and_ends_the_run():
    rest = _rest()
    assert rest(_info(0.1, 0.0), P.success_radius) == 0.1
    assert rest(_info(0.1, 0.0, "timeout"), P.success_radius) == 0.0
    assert rest.run == 0 and rest.total == pytest.approx(0.1)


def test_rest_cannot_be_farmed_by_stopping_and_starting():
    """Stop-start inside the goal for a whole trip: only new record runs are paid, so the trip
    earns at most NEED * C however long it lasts; here (runs of 10 decisions) 10 * C."""
    rest = _rest()
    for _ in range(100):
        for k in range(11):
            rest(_info(0.1, 0.0 if k < 10 else 0.2), P.success_radius)
    assert rest.total == pytest.approx(10 * 0.1)
    rest.reset()
    assert (rest.run, rest.best, rest.total) == (0, 0, 0.0)


def test_rest_speed_sets_what_counts_as_at_rest():
    rest = _rest(speed=0.1)
    assert rest(_info(0.1, 0.08), P.success_radius) == 0.1
    assert _rest()(_info(0.1, 0.08), P.success_radius) == 0.0


def test_a_successful_trip_earns_exactly_the_full_rest():
    """With the default rest speed a rest decision is one the env adds to its success hold: a trip
    that succeeds earned NEED * C, the last payment at the decision that ends it."""
    env = TidyCarryEnv("T1", P)
    env.reset(scene=CLEAR)
    robots = [Scripted("parker"), Scripted("easy")]
    rng = np.random.default_rng(0)
    for i, r in enumerate(robots):
        r.reset(env, i, rng)
    rest = _rest()
    while True:
        *_, term, trunc, info = env.step(np.stack([r.act(env) for r in robots]))
        last = rest(info, P.success_radius)
        assert rest.run * P.decision_dt == pytest.approx(info["time_in_goal"])
        if term or trunc:
            break
    assert info["outcome"] == "success" and last == 0.1
    assert rest.total == pytest.approx(NEED * 0.1)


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


def _stream(a, lane, steps=400):
    ln = tp.Lane(a, lane, tp.lane_partners(a, lane, None))
    rng = np.random.default_rng(lane)
    seats = 1 if ln.partners else 2
    out = [ln.reset()]
    for _ in range(steps):
        out.append(ln.step(rng.uniform(-1, 1, (seats, 3)).astype(np.float32)))
    return out


@pytest.mark.parametrize("lane", [0, 1])
def test_rest_off_is_the_old_lane_and_on_only_adds_its_pay(lane):
    """Default (--r-rest 0) and the option given as 0: the same stream as without the option, and
    no "rest" in trip records. --r-rest C: the same observations, ends and trips (no extra random
    draw); rewards differ by exactly the pay, which the trip records sum."""
    base = ["--scenes", "empty-short", "--lanes", "2", "--scripted", "parker,firm",
            "--scripted-lanes", "1", "--seed", "2"]
    plain = _parse(base)
    del plain.r_rest, plain.rest_speed  # a namespace from before the option
    ref = _stream(plain, lane)
    zero = _stream(_parse(base + ["--r-rest", "0"]), lane)
    on = _stream(_parse(base + ["--r-rest", "0.3"]), lane)
    assert len(ref) == len(zero) == len(on)
    assert np.array_equal(ref[0], zero[0]) and np.array_equal(ref[0], on[0])
    trips, paid = 0, 0.0
    for x, y, z in zip(ref[1:], zero[1:], on[1:], strict=True):
        for k in (0, 5, 6):  # obs, final obs, guess targets
            assert (x[k] is None and y[k] is None and z[k] is None) or (
                np.array_equal(x[k], y[k]) and np.array_equal(x[k], z[k]))
        assert x[1] == y[1] and x[2:5] == y[2:5]
        assert x[2:4] == z[2:4]
        paid += z[1] - x[1]
        assert z[1] - x[1] in (0.0, pytest.approx(0.3))
        if x[4] is not None:
            trips += 1
            assert "rest" not in x[4] and "rest" not in y[4]
            assert {k: v for k, v in z[4].items() if k != "rest"} == x[4]
            assert z[4]["rest"] == pytest.approx(paid)
            paid = 0.0
    assert trips >= 2


@pytest.mark.parametrize("bad", [["--r-rest", "-1"], ["--r-rest", "nan"], ["--rest-speed", "0"],
                                 ["--rest-speed", "inf"]])
def test_bad_rest_settings_refused(bad):
    with pytest.raises(SystemExit, match="rest"):
        tp.check_rest_args(_parse(bad))


# --- parker ---------------------------------------------------------------------------------------


def test_parker_draws_its_spot_and_brake_in_range():
    env = TidyCarryEnv("T1", P)
    env.reset(scene=CLEAR)
    rng = np.random.default_rng(5)
    lo, hi = COMPLIANCE["parker"]
    assert COMPLIANCE["firm"][0] < lo < COMPLIANCE["mild"][0]
    assert COMPLIANCE["firm"][1] < hi < COMPLIANCE["mild"][1]
    assert PARK_SPOT < P.success_radius
    offs = []
    for _ in range(300):
        p = Scripted("parker")
        p.reset(env, 1, rng)
        off = float(np.hypot(*(p.park_spot - np.asarray(CLEAR.goal))))
        assert lo <= p.compliance <= hi and PARK_BRAKE[0] <= p.brake <= PARK_BRAKE[1]
        assert off <= PARK_SPOT and not p.parked and p.info["spot_offset"] == round(off, 3)
        offs.append(off)
    # uniform over the disc: about half the spots farther than PARK_SPOT / sqrt(2)
    assert 0.4 < np.mean(np.array(offs) > PARK_SPOT / np.sqrt(2)) < 0.6


# the draws each style made before parker existed, in their order
OLD_DRAWS = {"easy": 3, "firm": 3, "mild": 4, "changer": 4, "wrong": 4}


@pytest.mark.parametrize("style", sorted(OLD_DRAWS))
def test_other_styles_draw_what_they_drew_before(style):
    """Parker's draws are its own: every other style takes the same numbers from the stream and
    leaves it where it did, and has no spot and the old braking radius."""
    env = TidyCarryEnv("T1", P)
    env.reset(scene=CLEAR)
    rng, ref = np.random.default_rng(9), np.random.default_rng(9)
    p = Scripted(style)
    p.reset(env, 0, rng)
    lo, hi = COMPLIANCE[style]
    assert p.compliance == float(ref.uniform(lo, hi))
    assert p.speed == float(ref.uniform(0.25, 0.4))
    assert p.side == int(ref.choice((-1, 1)))
    for _ in range(OLD_DRAWS[style] - 3):
        ref.uniform(0.0, 1.0)
    assert rng.random() == ref.random()
    assert p.park_spot is None and p.brake == SLOW_RADIUS and not p.parked


@pytest.mark.parametrize("seat", [0, 1])
@pytest.mark.parametrize("seed", [0, 3])
def test_parker_stops_inside_the_goal_and_holds(seat, seed):
    """With an easy partner and success switched off (a long hold), parker brings the bar to its
    spot inside the goal circle and keeps it there, nearly still, for the next 10 s."""
    params = Params(success_hold=1000.0)
    env = TidyCarryEnv("T1", params)
    env.reset(scene=CLEAR)
    robots = [Scripted("easy"), Scripted("easy")]
    robots[seat] = Scripted("parker")
    rng = np.random.default_rng(seed)
    for i, r in enumerate(robots):
        r.reset(env, i, rng)
    parker = robots[seat]
    after = 0
    while after < 250:
        *_, term, trunc, info = env.step(np.stack([r.act(env) for r in robots]))
        assert not (term or trunc), info["outcome"]
        if parker.parked:
            after += 1
            assert info["goal_distance"] < P.success_radius
            if after > 50:
                assert np.hypot(*info["bar_lin_vel"][:2]) < P.success_speed
    assert parker.info["parked_at"] < 40.0


def test_parker_with_easy_succeeds_round_a_post():
    sc = next(s for s in test_scenes("T1", 32, key=3) if s.meta and s.meta.get("line_blocked"))
    env = TidyCarryEnv("T1", P)
    env.reset(scene=sc)
    robots = [Scripted("parker"), Scripted("easy")]
    rng = np.random.default_rng(0)
    for i, r in enumerate(robots):
        r.reset(env, i, rng)
    while True:
        *_, term, trunc, info = env.step(np.stack([r.act(env) for r in robots]))
        if term or trunc:
            break
    assert info["outcome"] == "success"


def test_parker_is_a_training_partner_but_not_in_the_validation_summary():
    a = argparse.Namespace(scripted="parker:1,firm", scripted_lanes=1)
    assert tp.scripted_spec(a) == [("parker", 1.0), ("firm", 1.0)]
    assert vs.SCRIPTED == ("easy", "firm", "mild", "changer")


def test_cross_eval_plays_script_parker(tmp_path):
    out = tmp_path / "ce.json"
    subprocess.run([sys.executable, str(Path(tp.__file__).with_name("cross_eval.py")), str(out),
                    "--kind", "empty-short", "--n", "2", "--scripted-pairs", "--focus", "p",
                    "p=script:parker", "e=script:easy"], check=True, capture_output=True)
    j = json.loads(out.read_text())
    trips = [t for t in j["trips"] if (t["a"], t["b"]) == ("p", "e")]
    assert len(trips) == 2 and all(t["seat0"]["style"] == "parker" for t in trips)
    assert all("brake" in t["seat0"] for t in trips)


def test_training_with_parker_and_rest_logs_the_rest(tmp_path):
    out = tmp_path / "run"
    subprocess.run([sys.executable, str(Path(tp.__file__)), "--output-dir", str(out), "--lanes",
                    "2", "--scenes", "empty-short", "--n-steps", "64", "--batch-size", "96",
                    "--epochs", "1", "--eval-n", "1", "--robot-steps", "384", "--log-every", "96",
                    "--seed", "1", "--torch-threads", "1", "--workers", "1", "--scripted",
                    "parker:1", "--scripted-lanes", "1", "--r-rest", "0.05"],
                   check=True, capture_output=True)
    rows = [json.loads(x) for x in (out / "outcomes.jsonl").read_text().splitlines()]
    assert rows and all("rest_sum" in r and "rest_mean" in r for r in rows)
    cfg = json.loads((out / "cmd.txt").read_text().split("\n", 1)[1])
    assert cfg["r_rest"] == 0.05 and cfg["rest_speed"] == P.success_speed
