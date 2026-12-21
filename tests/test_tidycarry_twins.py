"""Sight twins (twins.py, --sight-twins, twin_proto.py; team proposal C1)."""

import argparse
import dataclasses
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from who_leads.envs.tidycarry.env import TidyCarryEnv
from who_leads.envs.tidycarry.params import Params
from who_leads.envs.tidycarry.scene import route

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "tidycarry"))
import train_ppo as tp  # noqa: E402
import twins as tw  # noqa: E402

P = Params()
TRAIN = Path(tp.__file__)
PROTO = TRAIN.with_name("twin_proto.py")


def _kept(n=3, start=1):
    out, s = [], start
    while len(out) < n:
        pair = tw.twin_pair(s, P)
        if pair is not None:
            out.append(pair)
        s += 1
    return out


# --- the pairs ----------------------------------------------------------------------------------


def test_twins_differ_only_in_the_post_side():
    for base, a, b in _kept():
        for x in (a, b):
            assert (x.start_center, x.start_yaw, x.goal, x.seed, x.walls, x.time_limit_s,
                    x.arena) == (base.start_center, base.start_yaw, base.goal, base.seed,
                                 base.walls, base.time_limit_s, base.arena)
            assert len(x.obstacles) == 1
            assert x.obstacles[0].radius == base.obstacles[0].radius
        s, g = np.asarray(a.start_center), np.asarray(a.goal)
        d = (g - s) / np.linalg.norm(g - s)
        n = np.array((-d[1], d[0]))
        ca, cb = np.asarray(a.obstacles[0].center), np.asarray(b.obstacles[0].center)
        c0 = np.asarray(base.obstacles[0].center)
        assert (ca - s) @ d == pytest.approx((c0 - s) @ d) == pytest.approx((cb - s) @ d)
        la, lb = (ca - s) @ n, (cb - s) @ n
        assert la == pytest.approx(-lb) and la > 0  # A left of the line, B right, mirrored
        assert tw.TWIN_SHIFT[0] <= la - lb <= tw.TWIN_SHIFT[1]
        assert a.meta["shift"] == pytest.approx(la - lb, abs=1e-4)
        assert (a.meta["short_side"], b.meta["short_side"]) == ("right", "left")
        assert a.meta["twin_of"] == b.meta["twin_of"] == base.seed


def test_both_detours_are_feasible_and_closing_both_blocks():
    base, a, b = _kept(1)[0]
    for x in (a, b):
        assert route(x, P) is not None
        for side in ("left", "right"):
            closed = tw._closed(x, side)
            r = route(closed, P)
            assert r is not None
            other = "right" if side == "left" else "left"
            assert tw.route_side(x, r[1]) == other  # the open side is the one taken
        both = tw._closed(tw._closed(x, "left"), "right")
        assert route(both, P) is None


def test_held_out_pairs_are_never_drawn_in_training():
    assert all(tw.heldout(p[1].meta["twin_of"]) for p in tw.heldout_pairs(3, P))
    assert tw.twin_pair(-1, P) is None and tw.twin_pair(tw.TEST_SEED_BASE, P) is None
    a = _parse(["--scenes", "T1", "--lanes", "1", "--sight-twins", "1"])
    t = tw.Twins(a, 0, P)
    seeds = set()
    for _ in range(40):
        t.draw()
        seeds.add(t.trip["seed"])
    assert seeds and not any(tw.heldout(s) for s in seeds)
    assert all(1 <= s <= tw.TWIN_BANK for s in seeds)


def test_leak_test_blind_twins_play_identically_until_first_contact():
    """Both seats blind, the same actions: twin A and twin B give the same observations until a
    contact (the post's side is not visible in anything else); with a seeing seat they differ
    from the first observation."""
    env = TidyCarryEnv("T1", dataclasses.replace(P, obstacle_range=0.0))
    rng = np.random.default_rng(0)
    for _base, a, b in _kept(3):
        acts = rng.uniform(-1, 1, (400, 2, 3)).astype(np.float32)
        acts[:, 1] = acts[:, 0] * (-1, -1, 1)  # agree, so the bar travels
        runs = []
        for x in (a, b):
            o, _ = env.reset(scene=x)
            seq = [o]
            for act in acts:
                o, _, term, trunc, info = env.step(act)
                if info["bumped"] or term or trunc:
                    break
                seq.append(o)
            runs.append(seq)
        k = min(map(len, runs))
        assert k > 5
        assert all(np.array_equal(x, y) for x, y in zip(runs[0][:k], runs[1][:k], strict=True))
    seeing = TidyCarryEnv("T1", P)
    base, a, b = _kept(1)[0]
    assert not np.array_equal(seeing.reset(scene=a)[0], seeing.reset(scene=b)[0])


# --- the lanes ----------------------------------------------------------------------------------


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
    out = [(ln.reset(), ln.env.params.obstacle_range, ln.env.scene)]
    for _ in range(steps):
        out.append((ln.step(rng.uniform(-1, 1, (seats, 3)).astype(np.float32)),
                    ln.env.params.obstacle_range, ln.env.scene))
    return out


BASE = ["--scenes", "T1:0.5,empty-short:0.5", "--lanes", "2", "--seed", "3",
        "--scripted", "easy", "--scripted-lanes", "1", "--self-mirror", "0.5"]


def test_off_is_the_old_lane():
    plain = _parse(BASE)
    del plain.sight_twins, plain.sight_twins_mode  # a namespace from before the option
    zero = _parse(BASE + ["--sight-twins", "0"])
    for lane in (0, 1):
        x, y = _stream(plain, lane, 300), _stream(zero, lane, 300)
        assert np.array_equal(x[0][0], y[0][0])
        for (p, _, _), (q, _, _) in zip(x[1:], y[1:], strict=True):
            for k in (0, 5, 6):
                assert (p[k] is None and q[k] is None) or np.array_equal(p[k], q[k])
            assert p[1:5] == q[1:5]


def test_twin_trips_in_self_lanes_only_with_their_sight():
    a = _parse(BASE + ["--sight-twins", "0.6", "--noise-ramp", "1000"])
    script = _stream(a, 0, 400)  # lane 0: scripted
    assert all(r == P.obstacle_range for _, r, _ in script)
    assert all(s.meta is None or "twin_of" not in s.meta for _, _, s in script)
    out = _stream(a, 1, 1500)
    twin_trips = plain_trips = 0
    for (step, _r, _s) in out[1:]:
        ep = step[4]
        if ep is None:
            continue
        if "twin" in ep:
            twin_trips += 1
            assert ep["kind"] in ("T1tw", "T1tw~m")
            assert ep["twin"]["member"] in "AB" and ep["twin"]["seeing"] in (0, 1)
            assert not tw.heldout(ep["twin"]["seed"])
        else:
            plain_trips += 1
            assert not ep["kind"].startswith("T1tw")
    assert twin_trips and plain_trips
    for (_step, r, scene) in out:  # during a twin trip: one seat sees, the other is blind
        if scene.meta and "twin_of" in scene.meta:
            assert sorted(r) == [0.0, P.obstacle_range]
        else:
            assert r == P.obstacle_range


def test_ordinary_trips_keep_their_scene_stream():
    """The lane's own scene draws are made for every trip, twin or not: the k-th ordinary trip
    of a run with the flag is a trip the run without it also draws in the same position."""
    a = _parse(BASE + ["--sight-twins", "0.5"])
    off = _parse(BASE)
    on_ln, off_ln = tp.Lane(a, 1, None), tp.Lane(off, 1, None)
    for _ in range(30):
        k1 = on_ln._draw(on_ln.rng)
        k2 = off_ln._draw(off_ln.rng)
        assert k1 == k2


def test_plain_mode_is_the_same_draws_on_the_original_scene():
    a = _parse(BASE + ["--sight-twins", "1"])
    b = _parse(BASE + ["--sight-twins", "1", "--sight-twins-mode", "plain"])
    ta, tb = tw.Twins(a, 1, P), tw.Twins(b, 1, P)
    for _ in range(10):
        ka, sa, ra = ta.draw()
        kb, sb, rb = tb.draw()
        assert (ka, kb) == ("T1tw", "T1tp") and ra == rb
        assert {k: v for k, v in ta.trip.items() if k != "short_side"} == \
            {k: v for k, v in tb.trip.items() if k != "short_side"}
        base = tw.twin_pair(ta.trip["seed"], P)[0]
        assert sb == base and sa.obstacles != base.obstacles


@pytest.mark.parametrize("bad", [["--sight-twins", "-0.1"], ["--sight-twins", "1.5"],
                                 ["--sight-twins", "nan"],
                                 ["--sight-twins", "0.25", "--sight-ranges", "0,4"],
                                 ["--sight-twins", "0.25", "--sight-pairs", "0:4@1"]])
def test_bad_settings_refused(bad):
    with pytest.raises(SystemExit, match="sight-twins"):
        tp.check_partner_args(_parse(bad))


def test_defaults_off():
    a = _parse([])
    assert a.sight_twins == 0.0 and a.sight_twins_mode == "twins"
    assert tw.make_twins(a, 0, P) is None


# --- training and the prototype ----------------------------------------------------------------


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    out = tmp_path_factory.mktemp("tw") / "run"
    subprocess.run([sys.executable, str(TRAIN), "--output-dir", str(out), "--lanes", "2",
                    "--scenes", "T1", "--n-steps", "64", "--batch-size", "128", "--epochs", "1",
                    "--eval-n", "1", "--robot-steps", "512", "--log-every", "256", "--seed", "1",
                    "--torch-threads", "1", "--workers", "1", "--sight-twins", "0.5",
                    "--reader", "1"], check=True, capture_output=True)
    return out


def test_training_with_twins(run):
    rows = [json.loads(x) for x in (run / "outcomes.jsonl").read_text().splitlines()]
    assert rows and any(r["episodes"] for r in rows)
    cfg = json.loads((run / "cmd.txt").read_text().split("\n", 1)[1])
    assert cfg["sight_twins"] == 0.5 and cfg["sight_twins_mode"] == "twins"


def test_prototype_runs_and_reports(run, tmp_path):
    out = tmp_path / "proto.json"
    subprocess.run([sys.executable, str(PROTO), str(out), f"r={run / 'model.zip'}", "--n", "1",
                    "--jobs", "1"], check=True, capture_output=True)
    doc = json.loads(out.read_text())
    assert len(doc["trips"]) == 1 * 2 * 2 * 4
    assert {t["sight"] for t in doc["trips"]} == set(tw_sights())
    s = doc["summary"]["r"]
    assert set(s) == {"both", "s0", "s1", "none", "drop_flags"}
    assert s["both"]["units"] == 2 and "blind_cmd_short" in s["s0"]
    for t in doc["trips"]:
        assert t["short_side"] in ("left", "right")
        assert t["post_side"] in ("left", "right", "not_reached")


def tw_sights():
    import twin_proto

    return twin_proto.SIGHTS


def test_command_world_matches_the_env():
    import twin_proto

    v = twin_proto.command_world(np.array((1.0, 0.0, 0.0)), 0.0, 0, 0.5)
    assert v == pytest.approx((0.5, 0.0))
    v = twin_proto.command_world(np.array((0.0, 1.0, 0.0)), 0.0, 1, 0.5)
    assert v == pytest.approx((0.0, -0.5))  # seat 1 faces the other way
    v = twin_proto.command_world(np.array((0.0, 1.0, 0.0)), math.pi / 2, 0, 0.5)
    assert v == pytest.approx((-0.5, 0.0))
