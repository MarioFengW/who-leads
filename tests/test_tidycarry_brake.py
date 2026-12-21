"""--r-brake (reward.Brake, team proposal B3): stopping-envelope cost on the true geometry."""

import argparse
import json
import math
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from who_leads.envs.tidycarry.env import TidyCarryEnv
from who_leads.envs.tidycarry.params import Params
from who_leads.envs.tidycarry.scene import Scene, Shape

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "tidycarry"))
import reward as rw  # noqa: E402
import train_ppo as tp  # noqa: E402

P = Params()
ARENA = (14.0, 10.0)
EMPTY = Scene("T1", 1, ARENA, (), (), (3.0, 5.0), 0.0, (9.0, 5.0))
LEVEL = np.eye(3)  # bar along x


def _env(bar_pos, robot_pose, robot_vel=((0, 0, 0), (0, 0, 0)), bar_vel=(0,) * 6,
         angvel=(0, 0, 0), mat=LEVEL, scene=EMPTY):
    raw = {"robot_pose": np.array(robot_pose, float), "robot_vel": np.array(robot_vel, float),
           "bar_pos": np.array(bar_pos, float), "bar_mat": np.array(mat, float),
           "bar_vel": np.array(bar_vel, float), "bar_angvel_world": np.array(angvel, float)}
    return SimpleNamespace(scene=scene, raw_state=lambda: raw)


def _brake(w=1.0):
    return rw.Brake(argparse.Namespace(r_brake=w), P)


def _centre_env(**k):
    """Bar and bases in the middle of the empty arena (far from every wall)."""
    return _env((7.0, 5.0, 0.6), ((6.2, 5.0, 0.0), (7.8, 5.0, math.pi)), **k)


def test_v_safe():
    assert rw.v_safe(0.05) == 0.0 and rw.v_safe(-0.3) == 0.0 and rw.v_safe(0.0) == 0.0
    assert rw.v_safe(0.3) == pytest.approx(0.5)  # sqrt(2 * 0.5 * 0.25)
    assert rw.v_safe(0.15) == pytest.approx(math.sqrt(0.1))
    assert rw.BRAKE_ACCEL == P.max_accel == 0.5


def test_static_contact_events():
    assert rw.static_contact("touch:bar/post_3") == "bar"
    assert rw.static_contact("collision:robot0/wall_e") == "robot0"
    assert rw.static_contact("collision:box_2/robot1") == "robot1"
    assert rw.static_contact("touch:robot0/robot1") is None
    assert rw.static_contact("collision:bar/robot1") is None
    assert rw.static_contact("drop") is None and rw.static_contact("detach:robot0") is None


def test_every_contact_label_is_a_mover_or_a_static():
    """static_contact counts any label that is not a base or the bar as a static: every geom
    that can touch in the model is a base, the bar, a wall or an obstacle (the floor is the
    drop event)."""
    env = TidyCarryEnv("T4", P)
    env.reset(scene=Scene("T4", 1, ARENA, (Shape("box", (7.0, 8.0), half=(0.1, 1.0)),),
                          (Shape("cylinder", (9.0, 2.0), radius=0.2),
                           Shape("box", (4.0, 2.0), half=(0.3, 0.2))), (5.0, 5.0), 0.0,
                          (11.0, 5.0)))
    m = env.model
    labels = set()
    for g in range(m.ngeom):
        if m.geom_contype[g] or m.geom_conaffinity[g]:
            labels.add(env._geom_label[g])
    statics = labels - set(rw.CLEAR_BODIES) - {""}
    assert statics and all(rw.static_contact(f"touch:bar/{x}") == "bar" for x in statics)
    assert len(rw.ShapeSet.of_scene(env.scene).box_h) + len(
        rw.ShapeSet.of_scene(env.scene).post_r) == 4 + 1 + 2


def test_a_base_driving_at_a_wall():
    """Robot 1's base 0.1 m from the right wall (x = 14), driving at it at 0.4 m/s: v = 0.4,
    v_safe = sqrt(0.05), cost W (0.4 - sqrt(0.05))^2; the other bodies stand still."""
    x = 14.0 - 0.1 - 0.27
    env = _env((x - 0.8, 5.0, 0.6), ((x - 1.6, 5.0, 0.0), (x, 5.0, math.pi)),
               robot_vel=((0, 0, 0), (0.4, 0, 0)))
    b = _brake(2.0)
    b.reset(env)
    d, v = b.measure(env)
    assert d["robot1"] == pytest.approx(0.1, abs=1e-12)
    assert v["robot1"] == pytest.approx(0.4, abs=1e-9)
    assert v["robot0"] == pytest.approx(0.0, abs=1e-9) and v["bar"] == pytest.approx(0, abs=1e-9)
    want = -2.0 * (0.4 - math.sqrt(0.05)) ** 2
    assert b(env) == pytest.approx(want, rel=1e-6)
    assert b.total == pytest.approx(want, rel=1e-6)
    assert b.excess_max == pytest.approx(0.4 - math.sqrt(0.05), rel=1e-6)


@pytest.mark.parametrize("vel, cost", [((-0.4, 0, 0), False),  # moving away
                                       ((0, 0.4, 0), False),  # sliding along the wall
                                       ((0.1, 0, 0), False),  # creeping: below v_safe(0.1)
                                       ((0.3, 0, 0), True)])
def test_away_along_and_creeping_are_free(vel, cost):
    x = 14.0 - 0.1 - 0.27
    env = _env((x - 0.8, 5.0, 0.6), ((x - 1.6, 5.0, 0.0), (x, 5.0, math.pi)),
               robot_vel=((0, 0, 0), vel))
    b = _brake()
    b.reset(env)
    assert (b(env) < 0) == cost


def test_open_space_is_free_at_full_speed():
    """Every body 3.9+ m from the walls (v_safe > 1.9 m/s), moving and turning at the limits
    (0.5 m/s, 1.57 rad/s: the bar's end at most 0.5 + 0.9 * 1.57 = 1.9 m/s): no cost."""
    env = _centre_env(robot_vel=((0.4, 0.3, 1.57), (0.4, 0.3, 1.57)),
                      bar_vel=(0.4, 0.3, 0, 0, 0, 0), angvel=(0, 0, 1.57))
    b = _brake()
    b.reset(env)
    assert b(env) == 0.0 and b.excess_max == 0.0


def test_a_turning_base_closes_with_its_corner():
    """A base square to the right wall turning at w rad/s, its centre still: its front corner
    moves toward the wall at 0.25 |w| (half width times w)."""
    x = 14.0 - 0.2 - 0.27
    for w in (1.0, -1.5):
        env = _env((x - 0.8, 5.0, 0.6), ((x - 1.6, 5.0, 0.0), (x, 5.0, 0.0)),
                   robot_vel=((0, 0, 0), (0, 0, w)))
        b = _brake()
        b.reset(env)
        assert b.measure(env)[1]["robot1"] == pytest.approx(0.25 * abs(w), rel=1e-3)


def test_a_swinging_bar_end_counts_though_its_centre_stands_still():
    """A level bar along x, 0.3 m below the top wall (y = 10), turning about its standing centre
    at 1 rad/s: its +x end rises at 0.9 m/s. v_safe(0.3) = 0.5, so the cost is W 0.4^2. A cost
    from the centre's speed alone would be 0."""
    y = 10.0 - 0.08 - 0.3
    env = _env((7.0, y, 0.6), ((3.0, 5.0, 0.0), (11.0, 5.0, 0.0)), angvel=(0, 0, 1.0))
    b = _brake(3.0)
    b.reset(env)
    d, v = b.measure(env)
    assert d["bar"] == pytest.approx(0.3, abs=1e-12)
    assert v["bar"] == pytest.approx(0.9, rel=1e-3)
    assert b(env) == pytest.approx(-3.0 * 0.4 ** 2, rel=5e-3)
    env2 = _env((7.0, y, 0.6), ((3.0, 5.0, 0.0), (11.0, 5.0, 0.0)), bar_vel=(0.3, 0, 0, 0, 0, 0))
    b.reset(env2)
    assert b.measure(env2)[1]["bar"] == pytest.approx(0.0, abs=1e-9)  # sliding along: free


def test_a_bar_moving_into_a_post():
    """The bar's middle 0.2 m from a post, the bar moving at it at 0.6 m/s."""
    post = Scene("T4", 1, ARENA, (), (rw_post((7.0, 5.0 + 0.08 + 0.2 + 0.1), 0.1),),
                 (3.0, 5.0), 0.0, (11.0, 5.0))
    env = _env((7.0, 5.0, 0.6), ((6.2, 5.0, 0.0), (7.8, 5.0, math.pi)),
               bar_vel=(0, 0.6, 0, 0, 0, 0), scene=post)
    b = _brake()
    b.reset(env)
    d, v = b.measure(env)
    assert d["bar"] == pytest.approx(0.2, abs=1e-9) and v["bar"] == pytest.approx(0.6, rel=1e-6)
    assert b(env) == pytest.approx(-(0.6 - math.sqrt(0.15)) ** 2, rel=1e-5)


def rw_post(c, r):
    from who_leads.envs.tidycarry.scene import Shape

    return Shape("cylinder", tuple(c), radius=r)


def test_contact_speed_is_the_touching_bodys_before_the_contact():
    """Robot 1 creeps at the right wall (0.05 m/s) while the bar closes faster on the top wall
    (0.3 m/s): the contact speed is robot 1's, not the largest over the bodies."""
    x = 14.0 - 0.1 - 0.27
    env = _env((7.0, 9.5, 0.6), ((x - 1.6, 5.0, 0.0), (x, 5.0, math.pi)),
               robot_vel=((0, 0, 0), (0.05, 0, 0)), bar_vel=(0, 0.3, 0, 0, 0, 0))
    b = _brake()
    b.reset(env)
    assert b.measure(env)[1]["bar"] == pytest.approx(0.3, rel=1e-6)  # faster than robot 1
    b(env, ["touch:robot0/robot1"])  # not a static
    assert b.contact_speed is None
    b(env, ["touch:robot0/robot1", "collision:robot1/wall_e"])
    assert b.contact_speed == pytest.approx(0.05, rel=1e-6)
    b(env, ["touch:bar/wall_n"])  # only the first one
    assert b.contact_speed == pytest.approx(0.05, rel=1e-6)
    b.reset(env)
    assert b.contact_speed is None and b.total == 0.0 and b.excess_max == 0.0
    env2 = _env((x - 0.8, 5.0, 0.6), ((x - 1.6, 5.0, 0.0), (x, 5.0, math.pi)),
                robot_vel=((0, 0, 0), (0.05, 0, 0)), angvel=(0, 0, 1.0))
    b.reset(env2)
    b(env2, ["touch:bar/post_1"])
    assert b.contact_speed == pytest.approx(b.measure(env2)[1]["bar"])  # the bar's own


# --- train_ppo: flag, lanes, records ----------------------------------------------------------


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


def _drive(a, steps):
    """A self-play lane driven with the two seats agreeing (seat 1 gets seat 0's command in its
    own frame), a new random command every 40 decisions: trips that reach walls and obstacles
    at speed (random per-step actions mostly end in a detach in open space)."""
    ln = tp.Lane(a, 0, None)
    rng = np.random.default_rng(0)
    out, c = [ln.reset()], None
    for i in range(steps):
        if i % 40 == 0:
            c = rng.uniform(-1, 1, 3) * (1, 1, 0.3)
        out.append(ln.step(np.stack([c, c * (-1, -1, 1)]).astype(np.float32)))
    return out


KEYS = ("brake", "brake_excess_max", "contact_speed")


@pytest.mark.parametrize("scenes", ["T4", "T8e"])
def test_off_is_the_old_lane_and_on_only_adds_its_cost(scenes):
    """Without the option, and with --r-brake 0: the same stream (observations, rewards, ends,
    trip records, guess targets) as a namespace from before the option. With W: the same
    observations, ends and trips; each reward lower by the cost (never higher), and the trip
    records carry brake (the summed difference), brake_excess_max and contact_speed."""
    base = ["--scenes", scenes, "--lanes", "2", "--seed", "3", "--contact-ends"]
    plain = _parse(base)
    del plain.r_brake  # a namespace from before the option
    steps = 600
    ref = _drive(plain, steps)
    zero = _drive(_parse(base + ["--r-brake", "0"]), steps)
    on = _drive(_parse(base + ["--r-brake", "4"]), steps)
    assert all(np.array_equal(x, y) for x, y in zip(  # the random-action lane too
        _stream(plain, 1, 100)[0], _stream(_parse(base + ["--r-brake", "0"]), 1, 100)[0],
        strict=True))
    trips, paid, costly, hits = 0, 0.0, 0, 0
    assert np.array_equal(ref[0], zero[0]) and np.array_equal(ref[0], on[0])
    for x, y, z in zip(ref[1:], zero[1:], on[1:], strict=True):
        for k in (0, 5, 6):
            assert (x[k] is None and y[k] is None and z[k] is None) or (
                np.array_equal(x[k], y[k]) and np.array_equal(x[k], z[k]))
        assert x[1] == y[1] and x[2:5] == y[2:5]
        assert x[2:4] == z[2:4]
        diff = z[1] - x[1]
        assert diff <= 1e-12
        costly += diff < -1e-9
        paid += diff
        if x[4] is not None:
            trips += 1
            for k in KEYS:
                assert k not in x[4] and k not in y[4]
            assert {k: v for k, v in z[4].items() if k not in KEYS} == x[4]
            assert z[4]["brake"] == pytest.approx(paid, abs=1e-5)
            assert z[4]["brake_excess_max"] >= 0
            hits += z[4]["contact_speed"] is not None
            paid = 0.0
    assert trips >= 2 and costly > 0 and hits > 0


def test_with_clear_true_both_costs_add_and_trip_reward_has_both():
    base = ["--scenes", "T4", "--lanes", "2", "--seed", "5", "--contact-ends"]
    ref = _drive(_parse(base), 400)
    c = _drive(_parse(base + ["--r-clear-true", "1"]), 400)
    b = _drive(_parse(base + ["--r-brake", "4"]), 400)
    cb = _drive(_parse(base + ["--r-clear-true", "1", "--r-brake", "4"]), 400)
    total = 0.0
    for x, y, z, w in zip(ref[1:], c[1:], b[1:], cb[1:], strict=True):
        assert w[1] == pytest.approx(y[1] + z[1] - x[1], abs=1e-9)
        total += w[1]
        if w[4] is not None:
            assert w[4]["trip_reward"] == pytest.approx(total, abs=1e-5)
            assert w[4]["brake"] == pytest.approx(z[4]["brake"])
            total = 0.0


@pytest.mark.parametrize("bad", [["--r-brake", "-1"], ["--r-brake", "nan"],
                                 ["--r-brake", "inf"]])
def test_bad_brake_settings_refused(bad):
    with pytest.raises(SystemExit, match="brake"):
        tp.check_brake_args(_parse(bad))
    with pytest.raises(SystemExit, match="brake"):
        tp.check_partner_args(_parse(bad))


def test_default_is_off():
    a = _parse([])
    assert a.r_brake == 0.0
    tp.check_brake_args(a)


def test_training_with_brake_logs_it(tmp_path):
    out = tmp_path / "run"
    subprocess.run([sys.executable, str(Path(tp.__file__)), "--output-dir", str(out), "--lanes",
                    "2", "--scenes", "T4", "--n-steps", "64", "--batch-size", "96",
                    "--epochs", "1", "--eval-n", "1", "--robot-steps", "384", "--log-every", "96",
                    "--seed", "1", "--torch-threads", "1", "--workers", "1", "--contact-ends",
                    "--r-brake", "2"], check=True, capture_output=True)
    rows = [json.loads(x) for x in (out / "outcomes.jsonl").read_text().splitlines()]
    assert rows and all(k in r for r in rows for k in (
        "brake_mean", "brake_excess_max_mean", "contact_speed_mean", "contact_trips"))
    assert any(r["episodes"] for r in rows)
    cfg = json.loads((out / "cmd.txt").read_text().split("\n", 1)[1])
    assert cfg["r_brake"] == 2.0
