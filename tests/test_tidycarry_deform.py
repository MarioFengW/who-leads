"""The scripted partner `deform` (partners.py, who-leads PROPOSAL B5): heads for the true
goal ignoring the post and bends its path sideways under a steady pull; and its preflight
pf_deform.py."""

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

from who_leads.envs.tidycarry.env import TidyCarryEnv
from who_leads.envs.tidycarry.params import Params
from who_leads.envs.tidycarry.partners import (
    COMPLIANCE,
    DEFORM_CAP,
    STOP_RADIUS,
    STYLES,
    Scripted,
)
from who_leads.envs.tidycarry.scene import Scene, Shape

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "tidycarry"))
import pf_deform as pf  # noqa: E402
import train_ppo as tp  # noqa: E402
import val_suite as vs  # noqa: E402

P = Params()
DT = P.decision_dt
CLEAR = Scene("T1", 5, (14.0, 10.0), (), (), (3.0, 5.0), 0.0, (9.0, 5.0), 45.0)
POST = Scene("T1", 7, (14.0, 10.0), (), (Shape("cylinder", (6.0, 5.0), radius=0.3),),
             (3.0, 5.0), 0.0, (10.0, 5.0), 45.0)


def _env(scene):
    env = TidyCarryEnv("T1", P)
    env.reset(scene=scene)
    return env


def _deform(seed=0):
    p = Scripted("deform")
    p.reset(_env(CLEAR), 1, np.random.default_rng(seed))
    p.speed = 0.3
    return p


AHEAD = np.array((4.0, 0.0))


def _pull(p, f_side, seconds, d=AHEAD):
    """Feel f_side N along n (= +y for a goal along +x) for `seconds`; returns the last own v."""
    v = None
    for _ in range(round(seconds / DT)):
        v = p._deform(np.array((0.0, f_side)), d, float(np.hypot(*d)), p.speed, DT)
    return v


def test_deform_is_the_last_style_and_draws_like_firm():
    assert STYLES[-1] == "deform" and STYLES[:-1] == (
        "easy", "firm", "wrong", "mild", "changer", "parker", "offby")
    assert COMPLIANCE["deform"] == (0.1, 0.3)
    env = _env(CLEAR)
    rng, ref = np.random.default_rng(4), np.random.default_rng(4)
    p = Scripted("deform")
    p.reset(env, 0, rng)
    assert p.compliance == float(ref.uniform(0.1, 0.3))
    assert p.speed == float(ref.uniform(0.25, 0.4))
    assert p.side == int(ref.choice((-1, 1)))
    assert rng.random() == ref.random()  # nothing else drawn
    assert p.bias == 0.0 and p.bias_trace == [] and p.bias_replay is None
    assert p.give_up_after == math.inf and p.off_spot is None and p.park_spot is None


@pytest.mark.parametrize("style", [s for s in STYLES if s != "deform"])
def test_other_styles_keep_no_bias_state(style):
    env = _env(POST)
    p = Scripted(style)
    p.reset(env, 0, np.random.default_rng(1))
    assert p.bias_trace is None and p.bias == 0.0
    p.act(env)
    assert p.bias_trace is None and p.bias == 0.0


def test_steady_10N_pull_gives_about_0_2_mps_after_0_8_s():
    p = _deform()
    _pull(p, 10.0, 0.8)
    assert p.bias == pytest.approx(0.198, abs=0.005)
    q = _deform()
    _pull(q, -10.0, 0.8)
    assert q.bias == pytest.approx(-p.bias)


def test_dead_zone_saturation_cap_and_decay():
    p = _deform()
    _pull(p, 3.0, 2.0)  # inside the 3 N dead zone
    assert p.bias == 0.0
    a, b = _deform(), _deform()
    _pull(a, 14.0, 0.5)
    _pull(b, 21.0, 0.5)  # saturates at 11 N effective, as 14 N does
    assert a.bias == b.bias > 0
    _pull(b, 21.0, 30.0)
    assert b.bias == pytest.approx(DEFORM_CAP)
    before = b.bias
    _pull(b, 0.0, 1.5)  # no pull: decays with tau 1.5 s
    assert b.bias == pytest.approx(before * math.exp(-round(1.5 / DT) * DT / 1.5), rel=1e-9)
    # a pull along the carry direction (not along n) does nothing
    c = _deform()
    for _ in range(50):
        c._deform(np.array((15.0, 0.0)), np.array((4.0, 0.0)), 4.0, c.speed, DT)
    assert c.bias == 0.0


def test_own_velocity_adds_the_bias_capped_tapered_and_stops():
    p = _deform()
    p.bias = 0.0
    v = _pull(p, 30.0, 3.0)
    assert np.hypot(*v) == pytest.approx(p.speed) and v[1] > 0.15 and v[0] > 0
    # braking taper: the own speed scales like the other styles' (speed / self.speed)
    w = p._deform(np.zeros(2), np.array((0.5, 0.0)), 0.5, p.speed * 0.5, DT)
    assert np.hypot(*w) <= p.speed * 0.5 + 1e-12
    # inside the stop radius: no own motion, the bias still decays
    b = p.bias
    z = p._deform(np.zeros(2), np.array((STOP_RADIUS / 2, 0.0)), STOP_RADIUS / 2, 0.0, DT)
    assert not z.any() and abs(p.bias) < abs(b)
    assert len(p.bias_trace) == round(3.0 / DT) + 2


def test_deform_ignores_the_post():
    env = _env(POST)
    d, f = Scripted("deform"), Scripted("firm")
    for x in (d, f):
        x.reset(env, 0, np.random.default_rng(2))
    c = np.asarray(POST.start_center, float)
    tgt, final = d.target(env, c)
    assert final and np.allclose(tgt, POST.goal) and d.detour is None
    _, final_f = f.target(env, c)
    assert not final_f and f.detour is not None  # firm does take the detour


def _trip(styles, scene, seed, replay=None, steps=1125):
    env = _env(scene)
    rng = np.random.default_rng(seed)
    robots = [Scripted(s) for s in styles]
    for i, r in enumerate(robots):
        r.reset(env, i, rng)
        if r.style == "deform":
            r.bias_replay = replay
    acts = []
    for _ in range(steps):
        a = np.stack([r.act(env) for r in robots])
        acts.append(a)
        *_, term, trunc, info = env.step(a)
        if term or trunc:
            break
    return info, robots, np.array(acts)


@pytest.mark.parametrize("seat", [0, 1])
def test_replaying_its_own_trace_reproduces_the_trip_exactly(seat):
    styles = ["firm", "firm"]
    styles[seat] = "deform"
    info, robots, acts = _trip(styles, POST, seed=3, steps=400)
    trace = np.array(robots[seat].bias_trace)
    assert np.abs(trace).max() > 0.01  # the pull did bend it
    info2, robots2, acts2 = _trip(styles, POST, seed=3, replay=trace, steps=400)
    assert np.array_equal(acts, acts2) and robots2[seat].bias_trace == list(trace)
    # another trace changes the trip
    _, _, acts3 = _trip(styles, POST, seed=3, replay=np.zeros_like(trace), steps=400)
    assert not np.array_equal(acts, acts3)


def test_deform_is_a_training_partner_but_not_in_the_validation_summary():
    a = argparse.Namespace(scripted="deform:1,firm", scripted_lanes=1)
    assert tp.scripted_spec(a) == [("deform", 1.0), ("firm", 1.0)]
    assert "deform" not in vs.SCRIPTED


def test_preflight_helpers():
    perm = pf.derangement(9, 0)
    assert sorted(perm) == list(range(9)) and all(p != i for i, p in enumerate(perm))
    assert pf.derangement(2, 5) == [1, 0]
    seeds = pf.blocked_scenes(5, 0, P)
    assert len(set(seeds)) == 5
    assert all(pf.post_blocks(pf.make_scene("T1", s, P), P) for s in seeds)
    assert pf.blocked_scenes(5, 0, P) == seeds  # fixed by --seed


def test_preflight_smoke(tmp_path):
    out = tmp_path / "pf.json"
    pf.main([str(out), "--n", "4", "--rows"])
    j = json.loads(out.read_text())
    assert set(j["conditions"]) == {"firm+deform", "firm+deform_perm"}
    for c in j["conditions"].values():
        assert c["n"] == 4 and sum(c["outcomes"].values()) == 4
    assert j["bars"]["model_deform"]["pass"] is None
    assert j["verdict"] in ("fail", "incomplete")
    rows = j["rows"]
    assert [r["scene_seed"] for r in rows["firm+deform"]] == j["meta"]["scene_seeds"]
    assert [r["replayed_from"] for r in rows["firm+deform_perm"]] == j["meta"]["derangement"]
    assert [r["deform_seat"] for r in rows["firm+deform"]] == [0, 1, 0, 1]
    # matched partner draws: firm's personality is the same in both conditions
    for x, y in zip(rows["firm+deform"], rows["firm+deform_perm"], strict=True):
        s = 1 - x["deform_seat"]
        assert x[f"seat{s}"] == y[f"seat{s}"]
    with pytest.raises(SystemExit):
        pf.main([str(out), "--n", "1"])
    with pytest.raises(SystemExit):
        pf.main([str(out), "--rules", "train"])
