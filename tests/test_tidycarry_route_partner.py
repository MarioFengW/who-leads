"""The scripted practice partner `route` (scripts/tidycarry/route_partner.py)."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

SCRIPTS = Path(__file__).parents[1] / "scripts" / "tidycarry"
sys.path.insert(0, str(SCRIPTS))

import lanes  # noqa: E402
import next_ref  # noqa: E402
import next_teach  # noqa: E402
import train_ppo as tp  # noqa: E402
from scenes import make_scene  # noqa: E402

from who_leads.envs.tidycarry.env import TidyCarryEnv  # noqa: E402
from who_leads.envs.tidycarry.params import Params  # noqa: E402
from who_leads.envs.tidycarry.partners import Scripted  # noqa: E402


def _args(monkeypatch, *argv):
    cap = {}
    orig = argparse.ArgumentParser.parse_args

    def grab(self, *x, **k):
        cap["a"] = orig(self, ["--output-dir", "/unused", "--lanes", "2", "--scenes", "T4", *argv])
        raise SystemExit

    monkeypatch.setattr(argparse.ArgumentParser, "parse_args", grab)
    with pytest.raises(SystemExit):
        tp.main()
    monkeypatch.undo()
    return cap["a"]


def _env():
    env = TidyCarryEnv("T4", Params())
    env.reset(scene=make_scene("T4", 3, env.params))
    return env


def test_acts_as_the_teacher_of_its_seat_with_its_drawn_compliance():
    from route_partner import MARGINS, RoutePartner

    a, b = _env(), _env()
    p = RoutePartner()
    p.reset(a, 1, np.random.default_rng(0))
    assert 0.0 <= p.compliance <= 0.3
    pilot = next_ref.Pilot(b.scene, b.params, MARGINS, 4.0, v_max=0.42, wait=0.25,
                           follow={"look": 0.5, "dv": 5})
    for _ in range(40):
        want = next_teach.teacher_actions(b, pilot.twist(b), p.compliance)[1]
        got = p.act(a)
        assert np.array_equal(got, want)
        for env in (a, b):
            env.step(np.stack((np.zeros(3), got)).astype(np.float32))


def test_without_a_route_it_is_the_firm_partner(monkeypatch):
    from route_partner import RoutePartner

    monkeypatch.setattr(next_ref, "plan", lambda *_: (None, None))
    env = _env()
    p, firm = RoutePartner(), Scripted("firm")
    p.reset(env, 0, np.random.default_rng(1))
    firm.reset(env, 0, np.random.default_rng(1))
    for _ in range(5):
        got = p.act(env)
        assert np.array_equal(got, firm.act(env))
        env.step(np.stack((got, np.zeros(3))).astype(np.float32))
    assert p.no_route and p.pilot.plans == 1


def test_lane_counts_its_trips_apart(monkeypatch):
    a = _args(monkeypatch, "--scripted", "easy:1,route:3", "--scripted-lanes", "2")
    assert lanes.scripted_spec(a) == [("easy", 1.0), ("route", 3.0)]
    ln = lanes.Lane(a, 0, lanes.lane_partners(a, 0, None))
    assert ln.scripted and ln.reset().shape[0] == 1
    kinds = [ep["kind"] for _ in range(2500)
             if (ep := ln.step(np.zeros((1, 3), np.float32))[4]) is not None]
    assert kinds and set(kinds) <= {"T4@s:easy", "T4@s:route"}


def test_critic_lane_refuses_it(monkeypatch):
    a = _args(monkeypatch, "--scripted", "route:1", "--scripted-lanes", "1", "--critic-lane")
    with pytest.raises(SystemExit, match="route"):
        lanes.scripted_spec(a)


def test_other_runs_do_not_load_it():
    code = ("import sys, argparse, train_ppo, lanes; "
            "a = argparse.Namespace(scripted='easy:1', scripted_lanes=1, lanes=1, pool=''); "
            "lanes.lane_partners(a, 0, None); "
            "assert not {'route_partner', 'next_ref', 'next_teach'} & set(sys.modules)")
    env_path = f"{SCRIPTS}:{SCRIPTS.parents[1] / 'src'}"
    subprocess.run([sys.executable, "-c", code], check=True, env={"PYTHONPATH": env_path})
