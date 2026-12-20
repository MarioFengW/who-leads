"""The scripted partner `offby` (partners.py): a reasonable firm partner whose goal is off by a
drawn 0.3-2.0 m; it gives up after being pulled against its wish for a drawn 0.5-2.0 s."""

import argparse
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from who_leads.envs.tidycarry.env import TidyCarryEnv
from who_leads.envs.tidycarry.params import Params
from who_leads.envs.tidycarry.partners import (
    ARENA_MARGIN,
    COMPLIANCE,
    OFF_GIVE_UP,
    OFF_RANGE,
    SLOW_RADIUS,
    STYLES,
    Scripted,
)
from who_leads.envs.tidycarry.scene import Scene

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "tidycarry"))
import train_ppo as tp  # noqa: E402
import val_suite as vs  # noqa: E402

P = Params()
CLEAR = Scene("T1", 5, (14.0, 10.0), (), (), (3.0, 5.0), 0.0, (9.0, 5.0), 45.0)
CORNER = Scene("T1", 6, (14.0, 10.0), (), (), (6.0, 5.0), 0.0, (12.0, 8.0), 45.0)  # goal near walls


def _env(scene):
    env = TidyCarryEnv("T1", P)
    env.reset(scene=scene)
    return env


def test_offby_draws_in_range():
    env = _env(CLEAR)
    rng = np.random.default_rng(5)
    assert COMPLIANCE["offby"] == (0.1, 0.5)
    g = np.asarray(CLEAR.goal)
    angles, offs = [], []
    for _ in range(400):
        p = Scripted("offby")
        p.reset(env, 1, rng)
        v = p.off_spot - g
        off = float(np.hypot(*v))
        assert 0.1 <= p.compliance <= 0.5
        assert OFF_GIVE_UP[0] <= p.give_up_after <= OFF_GIVE_UP[1]
        assert OFF_RANGE[0] <= p.info["offset_drawn"] <= OFF_RANGE[1]
        assert p.info["offset"] == round(off, 3) and p.info["compliance"] == round(p.compliance, 3)
        assert p.info["give_up_after"] == round(p.give_up_after, 3)
        assert p.wrong_spot is None and p.park_spot is None and p.brake == SLOW_RADIUS
        assert not p.gave_up and "gave_up_at" not in p.info
        offs.append(off)
        angles.append(math.atan2(v[1], v[0]))
    # the goal is 4+ m from every wall here: nothing is clipped, offsets span the range
    assert min(offs) >= OFF_RANGE[0] - 1e-9 and max(offs) <= OFF_RANGE[1] + 1e-9
    assert 0.4 < np.mean(np.array(offs) > np.mean(OFF_RANGE)) < 0.6
    assert all(0.15 < np.mean(np.cos(np.array(angles) - c) > 0) and
               np.mean(np.cos(np.array(angles) - c) > 0) < 0.85 for c in (0.0, math.pi / 2))


def test_offby_spot_is_clipped_inside_the_arena():
    env = _env(CORNER)
    rng = np.random.default_rng(1)
    w, h = CORNER.arena
    clipped = 0
    for _ in range(300):
        p = Scripted("offby")
        p.reset(env, 0, rng)
        x, y = p.off_spot
        assert ARENA_MARGIN - 1e-9 <= x <= w - ARENA_MARGIN + 1e-9
        assert ARENA_MARGIN - 1e-9 <= y <= h - ARENA_MARGIN + 1e-9
        clipped += p.info["offset"] < p.info["offset_drawn"] - 1e-3
    assert clipped > 0


# the draws each style makes, in their order; offby's come only after all of them
DRAWS = {"easy": 3, "firm": 3, "mild": 4, "changer": 4, "wrong": 4, "parker": 6}


@pytest.mark.parametrize("style", sorted(DRAWS))
def test_other_styles_draw_what_they_drew_before_offby(style):
    env = _env(CLEAR)
    rng, ref = np.random.default_rng(9), np.random.default_rng(9)
    p = Scripted(style)
    p.reset(env, 0, rng)
    lo, hi = COMPLIANCE[style]
    assert p.compliance == float(ref.uniform(lo, hi))
    assert p.speed == float(ref.uniform(0.25, 0.4))
    assert p.side == int(ref.choice((-1, 1)))
    for _ in range(DRAWS[style] - 3):
        ref.uniform(0.0, 1.0)
    assert rng.random() == ref.random()
    assert p.off_spot is None and not ({"offset", "offset_drawn", "give_up_after"} & set(p.info))
    assert p.give_up_after == (math.inf if style != "mild" else p.give_up_after)


def test_offby_draws_after_the_common_ones():
    env = _env(CLEAR)
    rng, ref = np.random.default_rng(3), np.random.default_rng(3)
    p = Scripted("offby")
    p.reset(env, 0, rng)
    assert p.compliance == float(ref.uniform(0.1, 0.5))
    ref.uniform(0.25, 0.4), ref.choice((-1, 1))
    assert p.info["offset_drawn"] == round(float(ref.uniform(*OFF_RANGE)), 3)
    ref.uniform(-math.pi, math.pi)
    assert p.give_up_after == float(ref.uniform(*OFF_GIVE_UP))
    assert rng.random() == ref.random()


def _trip(styles, scene, seed, steps=1125):
    env = _env(scene)
    rng = np.random.default_rng(seed)
    robots = [Scripted(s) for s in styles]
    for i, r in enumerate(robots):
        r.reset(env, i, rng)
    for _ in range(steps):
        *_, term, trunc, info = env.step(np.stack([r.act(env) for r in robots]))
        if term or trunc:
            break
    return info, robots, env


def test_offby_with_easy_leads_to_its_own_spot():
    """Nobody pulls against it: it carries the bar to its off spot, not into the goal circle."""
    info, robots, env = _trip(("offby", "easy"), CLEAR, seed=1, steps=750)
    spot = robots[0].off_spot
    assert robots[0].info["offset"] > 1.0 and info["outcome"] != "success"
    assert np.hypot(*(env.raw_state()["bar_pos"][:2] - spot)) < 0.15
    assert not robots[0].gave_up


@pytest.mark.parametrize("seat", [0, 1])
def test_firm_with_the_true_goal_makes_offby_give_up(seat):
    styles = ["firm", "firm"]
    styles[seat] = "offby"
    info, robots, _ = _trip(styles, CLEAR, seed=1)
    assert robots[seat].gave_up and robots[seat].info["gave_up_at"] > 0
    assert info["outcome"] == "success"


def test_offby_is_a_training_partner_but_not_in_the_validation_summary():
    assert "offby" in STYLES
    a = argparse.Namespace(scripted="offby:2,firm", scripted_lanes=1)
    assert tp.scripted_spec(a) == [("offby", 2.0), ("firm", 1.0)]
    with pytest.raises(SystemExit, match="unknown style"):
        tp.scripted_spec(argparse.Namespace(scripted="offby,bossy", scripted_lanes=1))
    assert vs.SCRIPTED == ("easy", "firm", "mild", "changer")


def test_cross_eval_plays_script_offby(tmp_path):
    out = tmp_path / "ce.json"
    subprocess.run([sys.executable, str(Path(tp.__file__).with_name("cross_eval.py")), str(out),
                    "--kind", "empty-short", "--n", "2", "--scripted-pairs", "--focus", "o",
                    "o=script:offby", "e=script:easy"], check=True, capture_output=True)
    j = json.loads(out.read_text())
    trips = [t for t in j["trips"] if (t["a"], t["b"]) == ("o", "e")]
    assert len(trips) == 2 and all(t["seat0"]["style"] == "offby" for t in trips)
    assert all({"offset", "offset_drawn", "give_up_after", "compliance"} <= set(t["seat0"])
               for t in trips)
