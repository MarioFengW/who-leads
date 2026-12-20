"""Who is more informed (AUDIT-SPEC 4.H): cross_eval's sight=R: seats, their trip fields (seat
ranges, informed seat, work over the trip and the approach window, lead share), their refusal in
val_suite / val_eval, and the default output unchanged."""

import importlib.util
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "tidycarry"))
import cross_eval as ce  # noqa: E402
import lineage as lin  # noqa: E402
import train_ppo as tp  # noqa: E402
import val_eval as ve  # noqa: E402
import val_suite as vs  # noqa: E402
from test_tidycarry_eval_diagnostics import cross_eval, fake_play, make_run  # noqa: E402

from who_leads.envs.tidycarry.obs import ObsSpace, observe_all  # noqa: E402
from who_leads.envs.tidycarry.params import Params  # noqa: E402
from who_leads.metrics.effort import work_split  # noqa: E402

BASE_COMMIT = "b54d71e"  # cross_eval.py before sight=
NEW = {"seat_ranges", "informed_seat", "post_collision", "useful_work", "opposing_work",
       "post_pass_s", "approach_s", "approach_useful_work", "approach_opposing_work",
       "lead_share"}


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    pytest.importorskip("stable_baselines3")
    root = tmp_path_factory.mktemp("informed")
    lin.lineage.cache_clear()
    out = {"plain": make_run(root, "plain", seed=0),
           "reader": make_run(root, "reader", 5, 5, seed=1),
           "other": make_run(root, "other", seed=2)}
    yield out
    lin.lineage.cache_clear()


# --- the prefix ----------------------------------------------------------------------------------


def test_parse_sight_both_orders_and_refusals():
    assert ce.parse_sight("sight=0:/r/m.zip") == (0.0, False, "/r/m.zip")
    assert ce.parse_sight("sight=1.5:mirror:/r/m.zip") == (1.5, True, "/r/m.zip")
    assert ce.parse_sight("mirror:sight=6:/r/m.zip") == (6.0, True, "/r/m.zip")
    assert ce.model_path("mirror:sight=6:/r/m.zip") == "/r/m.zip"
    assert ce.model_path("sight=6:/r/m.zip") == "/r/m.zip"
    assert ce.seat_sight("mirror:/r/m.zip") is None and ce.seat_sight("script:firm") is None
    assert not ce.has_sight("/r/sight=4:m.zip")
    for bad, msg in (("sight=4:script:firm", "scripted"), ("sight=4:mirror:script:firm",
                                                           "scripted"),
                     ("sight=-1:/m.zip", "R a range"), ("sight=nan:/m.zip", "R a range"),
                     ("sight=inf:/m.zip", "R a range"), ("sight=x:/m.zip", "R a range"),
                     ("sight=4", "R a range"), ("sight=4:sight=2:/m.zip", "twice"),
                     ("mirror:sight=4:mirror:/m.zip", "twice")):
        with pytest.raises(SystemExit, match=msg):
            ce.parse_sight(bad)


def test_informed_seat_and_post_collision():
    assert ce.informed_seat([0.0, 4.0], [0.0, None]) == 1
    assert ce.informed_seat([6.0, 1.5], [6.0, 1.5]) == 0
    assert ce.informed_seat([4.0, 4.0], [4.0, None]) is None
    assert ce.informed_seat([4.0, 4.0], [None, None]) is None
    assert ce.post_collision(["touch:bar/obstacle_0", "collision:base0/obstacle_1"])
    assert not ce.post_collision(["touch:bar/obstacle_0", "collision:arena_1/bar"])


def test_meta_jobs_and_benchmark_with_a_sight_seat(runs, tmp_path, monkeypatch):
    monkeypatch.setattr(ce, "play", fake_play)
    models = [f"t={runs['plain']}", f"t0=sight=0:{runs['plain']}",
              f"m6=mirror:sight=6:{runs['reader']}", "firm=script:firm"]
    plain = cross_eval(monkeypatch, tmp_path / "p.json", models[0], models[3])
    assert plain["meta"]["benchmark"] is True and "sight" not in plain["meta"]
    j = cross_eval(monkeypatch, tmp_path / "s.json", *models)
    assert j["meta"]["benchmark"] is False
    assert j["meta"]["sight"] == {"seats": {
        "t": {"range": None, "mirror": False, "model": runs["plain"]},
        "t0": {"range": 0.0, "mirror": False, "model": runs["plain"]},
        "m6": {"range": 6.0, "mirror": True, "model": runs["reader"]},
        "firm": {"range": None, "mirror": False, "model": None}}}
    def strip(m):
        return {k: v for k, v in m.items() if k not in ("sight", "lineage")}

    assert strip(j["meta"]) == {**strip(plain["meta"]), "benchmark": False}
    # the same lineage for the same model with and without the prefix
    assert j["meta"]["lineage"]["t0"] == j["meta"]["lineage"]["t"]
    opts = {(r["a"], r["b"]): r["job_options"][0]["sight"] for r in j["trips"] if r["i"] == 0}
    assert opts[("t0", "m6")] == [0.0, 6.0] and opts[("t", "firm")] == [None, None]
    assert opts[("firm", "t0")] == [None, 0.0]


@pytest.mark.parametrize("bad", ["s=sight=4:script:firm", "s=sight=-2:{p}", "s=sight=4{p}"])
def test_bad_sight_seats_are_refused_before_any_trip(runs, tmp_path, monkeypatch, bad):
    monkeypatch.setattr(ce, "play", fake_play)
    with pytest.raises(SystemExit):
        cross_eval(monkeypatch, tmp_path / "e.json", f"t={runs['plain']}",
                   bad.format(p=runs["plain"]))
    assert not (tmp_path / "e.json").exists()


# --- real trips ---------------------------------------------------------------------------------


def test_a_blind_seat_sees_no_obstacle_and_the_other_seat_the_rules_range(runs, monkeypatch):
    """What each policy is given: the blind seat's base observation is that of the scene without
    obstacles (walls within 4 m), the other seat's that of the spec rules (4 m)."""
    real = ce.ModelSeat.act
    checked = []

    def act(self, env, o):
        raw = env.raw_state()
        spec = Params()
        bare = ObsSpace.from_scene(SimpleNamespace(all_walls=env.scene.all_walls, obstacles=()))
        want = (observe_all(raw, bare, spec) if self.blind
                else observe_all(raw, env.obs_space, spec))[self.seat]
        assert o[self.seat, :tp.OBS_DIM].tobytes() == want.tobytes()
        checked.append(self.blind)
        return real(self, env, o)

    real_init = ce.ModelSeat.__init__

    def init(self, path, mirrored, knockout="none"):
        real_init(self, path, mirrored, knockout)
        self.blind = mirrored  # in this test the blind seat is the mirrored one

    monkeypatch.setattr(ce.ModelSeat, "act", act)
    monkeypatch.setattr(ce.ModelSeat, "__init__", init)
    for job in (((("b", f"sight=0:mirror:{runs['plain']}"), ("u", runs["other"]))),
                ((("u", runs["other"]), ("b", f"mirror:sight=0:{runs['plain']}")))):
        rows = ce.play((*job, "T1", 2, "spec", "spec", tp.SELECT_KEY,
                        {"knock": ["none", "none"], "time_limit": 2.0,
                         "sight": [0.0, None] if job[0][0] == "b" else [None, 0.0]}))
        blind = 0 if job[0][0] == "b" else 1
        assert all(r["seat_ranges"] == ([0.0, 4.0] if blind == 0 else [4.0, 0.0]) for r in rows)
        assert all(r["informed_seat"] == 1 - blind for r in rows)
    assert True in checked and False in checked


def test_new_fields_leave_the_old_ones_alone(runs, tmp_path, monkeypatch):
    """In a call with a sight= seat, a pair without one (and a pair whose sight= is the rules'
    own 4 m) plays exactly the trips of a call without it: the same fields, plus the new ones."""
    base = ["--n", "2", "--key", str(tp.SELECT_KEY), "--time-limit", "6"]
    plain = cross_eval(monkeypatch, tmp_path / "p.json", *base, "--focus", "t",
                       f"t={runs['reader']}", f"u={runs['plain']}", "firm=script:firm")
    sight = cross_eval(monkeypatch, tmp_path / "s.json", *base, "--focus", "t,t4",
                       f"t={runs['reader']}",
                       f"u={runs['plain']}", "firm=script:firm", f"t4=sight=4:{runs['reader']}")
    by = {(r["a"], r["b"], r["i"]): r for r in sight["trips"]}
    for r in plain["trips"]:
        s = by[(r["a"], r["b"], r["i"])]
        assert set(s) - set(r) == NEW and {k: s[k] for k in r} == r
        assert s["informed_seat"] is None and s["seat_ranges"] == [4.0, 4.0]
        if r["a"] == "t" and r["b"] == "u":
            t4 = by[("t4", "u", r["i"])]
            assert {k: t4[k] for k in r if k not in ("a",)} == {k: r[k] for k in r if k != "a"}
            assert t4["useful_work"] == s["useful_work"]
    assert plain["pairs"] == [p for p in sight["pairs"]
                              if {p["a"], p["b"]} <= {"t", "u", "firm"}]


def test_work_fields_of_real_trips(monkeypatch):
    """Scripted partners carry the bar: the trip's work is work_split over the decisions, the
    window is the 3 s before the post is passed, lead_share is the informed seat's share."""
    steps_seen = []
    real = ce.work_fields

    def spy(scene, steps, informed):
        steps_seen.append((scene, list(steps), informed))
        return real(scene, steps, informed)

    monkeypatch.setattr(ce, "work_fields", spy)
    rows = ce.play((("f", "script:firm"), ("e", "script:easy"), "T1", 4, "spec", "spec",
                    tp.SELECT_KEY, {"knock": ["none", "none"], "time_limit": None,
                                    "sight": [None, None]}))
    informed = 0
    for row, (scene, steps, inf) in zip(rows, steps_seen, strict=True):
        assert inf is None and row["lead_share"] is None
        t = np.array([x[0] for x in steps])
        assert abs(t[-1] - row["end_s"]) < 1e-6
        w = work_split(np.array([x[3] for x in steps]), np.array([x[4] for x in steps]),
                       np.array([x[1] for x in steps]))
        assert row["useful_work"] == [round(float(x), 4) for x in w.useful]
        assert row["opposing_work"] == [round(float(x), 4) for x in w.opposing]
        assert sum(row["useful_work"]) > 0
        if row["post_pass_s"] is not None:
            informed += 1
            a, b = row["approach_s"]
            assert b == row["post_pass_s"] and abs(a - max(0.0, b - 3.0)) < 1e-6
            assert all(x <= y + 1e-3 for x, y in zip(row["approach_useful_work"],
                                                      row["useful_work"], strict=True))
            again = real(scene, steps, 1)
            sel = (t > a + 1e-9) & (t <= b + 1e-9)
            u = work_split(np.array([x[3] for x in steps])[sel],
                           np.array([x[4] for x in steps])[sel],
                           np.array([x[1] for x in steps])[sel]).useful  # raw, not rounded
            assert again["approach_useful_work"] == [round(float(x), 4) for x in u]
            assert again["lead_share"] == (round(float(u[1] / u.sum()), 4) if u.sum() > 0
                                           else None)
        assert row["post_collision"] in (True, False)
    assert informed > 0  # some trips passed the post


def test_work_fields_window_on_a_made_up_trip():
    scene = SimpleNamespace(start_center=(0.0, 0.0), goal=(10.0, 0.0),
                            obstacles=(SimpleNamespace(center=(5.0, 1.0)),))
    dt = 0.25  # exact in binary, so the post (x = 5) is passed at t = 5 exactly
    steps = []
    for k in range(1, 41):  # 10 s at 1 m/s along x
        t = k * dt
        f = np.array([[3.0, 0.0], [1.0, 0.0]]) if t <= 5.0 else np.array([[1.0, 0.0],
                                                                           [-1.0, 0.0]])
        steps.append((t, dt, np.array([t, 0.0]), f, np.array([1.0, 0.0])))
    out = ce.work_fields(scene, steps, 1)
    assert out["post_pass_s"] == 5.0 and out["approach_s"] == [2.0, 5.0]
    assert out["approach_useful_work"] == [9.0, 3.0]  # 12 decisions in (2, 5]
    assert out["approach_opposing_work"] == [0.0, 0.0]
    assert out["lead_share"] == 0.25
    assert out["useful_work"] == [20.0, 5.0] and out["opposing_work"] == [0.0, 5.0]
    assert ce.work_fields(scene, steps, None)["lead_share"] is None
    short = [s for s in steps if s[0] < 4.9]
    assert ce.work_fields(scene, short, 1)["post_pass_s"] is None
    assert ce.work_fields(SimpleNamespace(**{**vars(scene), "obstacles": ()}), steps,
                          1)["approach_s"] is None


# --- defaults unchanged, and never a validation result --------------------------------------------


def test_default_output_is_byte_for_byte_the_one_before(runs, tmp_path, monkeypatch):
    try:
        old_src = subprocess.run(["git", "-C", str(ROOT), "show",
                                  f"{BASE_COMMIT}:scripts/tidycarry/cross_eval.py"],
                                 capture_output=True, text=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        pytest.skip(f"git or commit {BASE_COMMIT} not available")
    f = tmp_path / "cross_eval_base.py"
    f.write_text(old_src)
    spec = importlib.util.spec_from_file_location("cross_eval_base", f)
    old = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, "cross_eval_base", old)
    spec.loader.exec_module(old)
    for k, extra in enumerate(([], ["--time-limit", "5", "--focus", "t", "--knockout",
                                    "touch"])):
        argv = ["--n", "2", *extra, f"t={runs['reader']}", f"u={runs['plain']}",
                "firm=script:firm", f"m=mirror:{runs['reader']}"]
        monkeypatch.setattr(sys, "argv", ["cross_eval.py", str(tmp_path / f"old{k}.json"), *argv])
        old.main()
        monkeypatch.setattr(sys, "argv", ["cross_eval.py", str(tmp_path / f"new{k}.json"), *argv])
        ce.main()
        assert (tmp_path / f"new{k}.json").read_bytes() == (tmp_path / f"old{k}.json").read_bytes()


def test_val_suite_refuses_a_sight_seat(tmp_path):
    for arg in ("x=sight=0:/r/model.zip", "x=sight=4:mirror:/r/model.zip"):
        with pytest.raises(SystemExit, match="sight= is not allowed"):
            vs.split_robot(arg, "--stranger")


def test_val_eval_never_takes_a_result_with_a_sight_seat(tmp_path):
    import test_tidycarry_val_eval as tve

    doc = tve.suite_doc(tve.BASE, n=2, model="/R/A/model.zip", runs=tmp_path)
    assert ve.matches(doc, tve.SET, tmp_path, "/R/A/model.zip")
    for extra in ({"sight": {"seats": {}}},
                  {"cross_eval": {"meta": {"sight": {"seats": {"x": {"range": 0.0}}}}}}):
        assert not ve.matches({**doc, **extra}, tve.SET, tmp_path, "/R/A/model.zip")


def test_lead_share_from_raw_work_not_the_rounded_fields():
    """Tiny work (0.00004 / 0.00006 J, 0.000048 J twice): the rounded fields read 0 or 0.0001,
    the share is computed from the raw numbers (before: 0 and null)."""
    scene = SimpleNamespace(start_center=(0.0, 0.0), goal=(10.0, 0.0),
                            obstacles=(SimpleNamespace(center=(1.0, 0.0)),))
    for forces, share in (((4e-5, 6e-5), 0.6), ((4.8e-5, 4.8e-5), 0.5)):
        steps = [(1.0, 1.0, np.array([1.0, 0.0]), np.array([[forces[0], 0.0], [forces[1], 0.0]]),
                  np.array([1.0, 0.0]))]
        out = ce.work_fields(scene, steps, 1)
        assert out["approach_useful_work"] == [round(x, 4) for x in forces]  # 4 decimals
        assert out["lead_share"] == share
