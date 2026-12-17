"""Waypoint models in evaluation (audit Dec 17): every evaluator either provides the waypoint input with matched
spots or refuses the model; env-boundary guards; share validation; training metrics."""
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "carry3d"))

from cocarry import waypoint as wp  # noqa: E402

TRAIN = [sys.executable, "scripts/carry3d/sb3_pair.py", "--task", "postfloor", "--post-goal-frame", "--trip-progress",
         "--route-progress", "--eval-modes", "both", "--robot-steps", "2048", "--lanes", "1", "--n-steps", "1024",
         "--batch-size", "512", "--in-process", "--eval-scenes", "1", "--checkpoint-every", "100000"]


def _run(cmd, **kw):
    return subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT, **kw)


@pytest.fixture(scope="module")
def models(tmp_path_factory):
    d = tmp_path_factory.mktemp("wpeval")
    out = {}
    for name, extra in (("way", ["--waypoint-bonus", "5"]), ("plain", []),
                        ("same", ["--waypoint-bonus", "5", "--waypoint-shares", "same=0.75", "none=0.25"]),
                        ("hidden", ["--waypoint-bonus", "5", "--waypoint-hidden"]),
                        ("full", ["--waypoint-bonus", "5", "--waypoint-pay", "hit", "--waypoint-guide", "1",
                                  "--waypoint-done-flag", "--waypoint-shared"])):
        r = _run(TRAIN + ["--output-dir", str(d / name)] + extra)
        assert r.returncode == 0, r.stderr[-2000:]
        out[name] = d / name
    return out


def test_end_of_run_eval_scores_every_case(models):
    rows = json.loads((models["way"] / "eval.json").read_text())
    assert {r["waypoint_case"] for r in rows} == set(wp.BASE_CASES)  # "same" only for runs that trained with it
    assert all("probe_hit" in r["waypoint"] for r in rows)
    plain = json.loads((models["plain"] / "eval.json").read_text())
    assert all("waypoint_case" not in r for r in plain)


def test_onepost_eval_runs_matched_cases_and_reports_who_saw_a_spot(models, tmp_path):
    out = tmp_path / "e.json"
    r = _run([sys.executable, "scripts/carry3d/onepost_eval.py", str(models["way"]), str(models["plain"]), str(out),
              "--task", "postfloor", "--n", "2", "--workers", "1", "--modes", "both"])
    assert r.returncode == 0, r.stderr[-2000:]
    d = json.loads(out.read_text())
    rows = d["rows"]
    assert d["waypoint_cases"] == list(wp.BASE_CASES) and len(rows) == 2 * 4 * 2  # orders x cases x scenes
    from sb3_pair import PairEnv

    from cocarry import postfloor as pf

    scenes = pf.eval_scenes(2, blocked_share=0.5)
    for k in (0, 1):  # one matched spot per scene (every case and order), and it is the trip's own initial draw
        assert len({tuple(x["probe_spot"]) for x in rows if x["k"] == k}) == 1
        sc = scenes[k]
        first = PairEnv(pf.POSTFLOOR_EVAL_KEY * 1000 + k, 4.8, 0.25, 1.0, info_mode="both", task="postfloor",
                        start_goal=sc.as_tuple(), post_goal_frame=True, waypoint_bonus=0.0, waypoint_case="none").wp
        got = next(x["probe_spot"] for x in rows if x["k"] == k)
        np.testing.assert_allclose(got, first.probe, atol=1e-6)
    for x in rows:
        way_end = 0 if x["order"] == "AB" else 1  # A = the waypoint model
        holders = wp._HOLDERS[x["waypoint_case"]]
        assert (x["assigned0"], x["assigned1"]) == tuple(map(int, holders))
        assert x[f"sees{way_end}"] == int(holders[way_end]) and x[f"sees{1 - way_end}"] == 0
    assert any(k.endswith("wp_both") for k in d["summary"])


def test_onepost_eval_refuses_uninformed_modes_and_wrong_floor(models, tmp_path):
    base = [sys.executable, "scripts/carry3d/onepost_eval.py", str(models["way"]), str(tmp_path / "x.json"),
            "--n", "2", "--workers", "1"]
    assert _run(base + ["--task", "postfloor", "--modes", "informed_minus"]).returncode == 2
    assert _run(base + ["--task", "onepost", "--modes", "both"]).returncode == 2  # trained on postfloor


@pytest.mark.parametrize("tool", ["onepost_cross_eval", "sb3_stranger_eval"])
def test_one_post_and_open_floor_tools_refuse_post_floor_models(models, tmp_path, tool):
    if tool == "onepost_cross_eval":
        cmd = [sys.executable, "scripts/carry3d/onepost_cross_eval.py", str(tmp_path / "c"), f"W={models['way']}",
               f"P={models['plain']}", "--eval-key", "424242", "--n-blocked", "2", "--n-clear", "0"]
    else:
        cmd = [sys.executable, "scripts/carry3d/sb3_stranger_eval.py", str(models["way"]), str(models["plain"]),
               str(tmp_path / "s.json")]
    r = _run(cmd)
    assert r.returncode != 0 and ("waypoint" in r.stderr or "postfloor" in r.stderr), r.stderr[-1500:]


def test_seat_refuses_waypoint_models_without_the_input_and_masks_plain_ones(models):
    from sb3_stranger_eval import Seat, load

    way, plain = load(str(models["way"])), load(str(models["plain"]))
    with pytest.raises(ValueError):
        Seat(way)
    Seat(way, waypoint_ok=True)
    from sb3_pair import PairEnv

    row = PairEnv(4, 4.8, 0.25, 1.0, task="postfloor", post_goal_frame=True).reset()[0][0]  # a real input row
    dirty = row.copy()
    dirty[-120:][wp.WAYPOINT_SLOT] = wp.slot_values((0, 0), (3, 0), (1, 1))
    a, b = Seat(plain), Seat(plain)
    np.testing.assert_array_equal(a.act(row, 1.0), b.act(dirty, 1.0))


def test_warm_start_of_a_waypoint_model_is_refused_before_workers(models, tmp_path):
    r = _run([sys.executable, "scripts/carry3d/sb3_pair.py", "--output-dir", str(tmp_path / "w"), "--task",
              "postfloor", "--post-goal-frame", "--init-from", str(models["way"]), "--robot-steps", "1024",
              "--in-process", "--eval-modes", "both"], timeout=120)
    assert r.returncode != 0 and "waypoint" in (r.stderr + r.stdout), (r.stderr + r.stdout)[-1500:]


def test_env_refuses_waypoint_for_uninformed_holders():
    from sb3_pair import PairEnv

    for kw in ({"info_mode": "informed_minus"}, {"info_mode": "both_blind"}):
        with pytest.raises(ValueError):
            PairEnv(1, 4.8, 0.25, 1.0, task="postfloor", waypoint_bonus=5.0, **kw)
    with pytest.raises(ValueError):
        PairEnv(1, 4.8, 0.25, 0.5, task="postfloor", waypoint_bonus=5.0)
    PairEnv(1, 4.8, 0.25, 1.0, task="postfloor", waypoint_bonus=5.0, info_mode="both")


def test_shares_must_be_finite_everywhere():
    for bad in ([np.nan, 0.5, 0.25, 0.25], [0.25, 0.25, 0.25, np.inf], [0.3, 0.3, 0.3, 0.3], [-0.1, 0.6, 0.25, 0.25]):
        with pytest.raises(ValueError):
            wp.validate_shares(bad)
        with pytest.raises(ValueError):
            wp.draw(np.random.default_rng(0), None, None, bad)
    r = _run([sys.executable, "scripts/carry3d/sb3_pair.py", "--output-dir", "/nonexistent", "--task", "postfloor",
              "--waypoint-bonus", "5", "--eval-modes", "both", "--waypoint-shares", "nan", "0.5", "0.25", "0.25"])
    assert r.returncode == 2 and "shares" in r.stderr


def test_matched_spot_is_the_same_under_every_forced_case():
    from sb3_pair import PairEnv

    draws = {c: PairEnv(9, 4.8, 0.25, 1.0, task="postfloor", waypoint_bonus=0.0, waypoint_case=c).wp
             for c in wp.CASES}
    probe = draws["none"].probe
    assert draws["none"].spots == (None, None)
    assert draws["end0"].spots == (probe, None) and draws["end1"].spots == (None, probe)
    assert draws["both"].spots[0] == probe and draws["both"].spots[1] != probe
    assert draws["same"].spots == (probe, probe) and draws["same"].sides[0] == draws["same"].sides[1] != 0
    assert all(d.probe == probe for d in draws.values())


def test_training_metrics_are_rates_with_counts():
    from sb3_pair import OutcomeLog

    log = OutcomeLog(Path("/dev/null"))

    def info(case, hit, dec, probe, outcome="success", **kw):
        return {"outcome": outcome, "waypoint": {"case": case, "hit": hit, "hit_decision": dec, "probe_hit": probe},
                **kw}

    for i in (info("end1", [False, True], [-1, 9], True),
              info("both", [True, True], [12, 30], True, "timeout"),
              info("both", [False, False], [-1, -1], False),
              info("none", [False, False], [-1, -1], True),
              info("end0", [True, False], [5, -1], True, learner_end=0)):
        log._count_waypoint(i)
    w = log.wp
    assert w["end1|holder_hit"] == 1 and w["end1|holder_hit_success"] == 1
    assert w["both|n"] == 2 and w["both|both_hit"] == 1 and w["both|neither_hit"] == 1 and w["both|first0"] == 1
    assert w["both|hit0"] == 1 and w["both|hit1"] == 1  # per end, never summed into one rate above 1
    assert w["none|probe_hit"] == 1 and w["none|n"] == 1  # the hidden matched spot: the chance control
    assert w["us|n"] == 1 and w["us|holder_hit"] == 1  # pool: the learner's end held it


def test_waypoint_models_saved_without_observation_statistics_load(tmp_path):
    """--no-obs-norm saves no observation statistics (slot 6 then passes through raw, no pin needed): the loader reads
    the input width from the saved space (it used to recurse on venv.obs_rms)."""
    from sb3_stranger_eval import Seat, load

    r = _run(TRAIN + ["--output-dir", str(tmp_path / "raw"), "--no-obs-norm", "--waypoint-bonus", "5"])
    assert r.returncode == 0, r.stderr[-2000:]
    agent = load(str(tmp_path / "raw"))
    assert agent.waypoint and agent.task == "postfloor" and agent.frame_history == 4 and not agent.venv.norm_obs
    from sb3_pair import PairEnv

    env = PairEnv(4, 4.8, 0.25, 1.0, task="postfloor", post_goal_frame=True, waypoint_bonus=0.0, waypoint_case="end0")
    row = env.reset()[0][0]
    assert row[-120:][102] == 1.0  # end 0 sees its spot
    assert Seat(agent, waypoint_ok=True).act(row, 1.0).shape == (3,)


def test_same_and_hidden_runs_record_and_evaluate_their_cases(models):
    import pickle

    from sb3_pair import vecnorm_waypoint

    recs = {}
    for name in ("same", "hidden", "way"):
        with open(models[name] / "vecnormalize.pkl", "rb") as f:
            recs[name] = vecnorm_waypoint(pickle.load(f))
    assert recs["same"]["shares"] == [0.0, 0.0, 0.0, 0.25, 0.75] and not recs["same"]["hidden"]
    assert recs["hidden"]["hidden"] and recs["hidden"]["shares"] == list(wp.DEFAULT_SHARES)
    assert not recs["way"]["hidden"]
    rows = json.loads((models["same"] / "eval.json").read_text())
    assert list(dict.fromkeys(r["waypoint_case"] for r in rows)) == [*wp.BASE_CASES, "same"]  # "none" stays: the chance control
    rows = json.loads((models["hidden"] / "eval.json").read_text())
    assert list(dict.fromkeys(r["waypoint_case"] for r in rows)) == list(wp.BASE_CASES)
    assert all(r["waypoint_hidden"] for r in rows)


def test_onepost_eval_same_case_and_hidden_model(models, tmp_path):
    out = tmp_path / "s.json"
    r = _run([sys.executable, "scripts/carry3d/onepost_eval.py", str(models["same"]), str(out), "--task", "postfloor",
              "--n", "2", "--workers", "1", "--modes", "both"])
    assert r.returncode == 0, r.stderr[-2000:]
    d = json.loads(out.read_text())
    assert d["waypoint_cases"] == [*wp.BASE_CASES, "same"]
    same = [x for x in d["rows"] if x["waypoint_case"] == "same"]
    assert same and all(x["sees0"] == x["sees1"] == 1 for x in same)
    out = tmp_path / "h.json"
    r = _run([sys.executable, "scripts/carry3d/onepost_eval.py", str(models["hidden"]), str(out), "--task", "postfloor",
              "--n", "2", "--workers", "1", "--modes", "both", "--waypoint-cases", "end0", "same"])
    assert r.returncode == 0, r.stderr[-2000:]
    rows = json.loads(out.read_text())["rows"]
    assert {x["waypoint_case"] for x in rows} == {"end0", "same"}
    assert all(x["sees0"] == x["sees1"] == 0 and x["hidden0"] == x["hidden1"] == 1 for x in rows)


def test_seat_keeps_slot_6_at_zero_for_a_hidden_model(models):
    from sb3_pair import PairEnv
    from sb3_stranger_eval import Seat, load

    hid = load(str(models["hidden"]))
    assert hid.waypoint_hidden and not hid.waypoint
    env = PairEnv(4, 4.8, 0.25, 1.0, task="postfloor", post_goal_frame=True, waypoint_bonus=0.0,
                  waypoint_case="same")
    row = env.reset()[0][0]
    assert row[-120:][102] == 1.0  # the env shows a spot
    clean = row.copy()
    clean[-120:][wp.WAYPOINT_SLOT] = 0.0
    a, b = Seat(hid, waypoint_ok=True), Seat(hid)  # no refusal: it does not read the slot
    np.testing.assert_array_equal(a.act(row, 1.0), b.act(clean, 1.0))
    assert not a._hist[:, wp.WAYPOINT_SLOT].any()


def test_full_design_run_records_and_evaluates_with_the_done_flag(models, tmp_path):
    import pickle

    from sb3_pair import PairEnv, vecnorm_waypoint
    from sb3_stranger_eval import Seat, load

    with open(models["full"] / "vecnormalize.pkl", "rb") as f:
        rec = vecnorm_waypoint(pickle.load(f))
    assert (rec["pay_on"], rec["guide"], rec["done_flag"], rec["shared"]) == ("hit", 1.0, True, True)
    rows = json.loads((models["full"] / "eval.json").read_text())
    assert all(r["waypoint_done_flag"] for r in rows) and "waypoint_hidden" not in rows[0]
    full, way = load(str(models["full"])), load(str(models["way"]))
    assert full.waypoint_done_flag and not way.waypoint_done_flag
    env = PairEnv(4, 4.8, 0.25, 1.0, task="postfloor", post_goal_frame=True, waypoint_bonus=0.0,
                  waypoint_case="end0", waypoint_done_flag=True)
    row = env.reset()[0][0].copy()
    row[-120:][wp.DONE_INDEX] = 1.0  # as after a hit
    clean = row.copy()
    clean[-120:][wp.DONE_INDEX] = 0.0
    a, b = Seat(way, waypoint_ok=True), Seat(way, waypoint_ok=True)  # a model without the flag reads 103 as 0
    np.testing.assert_array_equal(a.act(row, 1.0), b.act(clean, 1.0))
    out = tmp_path / "f.json"
    r = _run([sys.executable, "scripts/carry3d/onepost_eval.py", str(models["full"]), str(models["way"]), str(out),
              "--task", "postfloor", "--n", "2", "--workers", "1", "--modes", "both", "--waypoint-cases", "end0"])
    assert r.returncode == 0, r.stderr[-2000:]
    for x in json.loads(out.read_text())["rows"]:
        full_end = 0 if x["order"] == "AB" else 1
        assert x[f"done_flag{full_end}"] == 1 and x[f"done_flag{1 - full_end}"] == 0


# --- review finding 1: matched diagnostics (joint hits, first hitter, passing side vs spot side) ---------------

def _trip(case, hit, dec, sides, probe_side=1, passing="left", label="BLOCKED", outcome="success"):
    return {"case": case, "label": label, "outcome": outcome, "hit": hit, "hit_decision": dec, "spot_sides": sides,
            "probe_side": probe_side, "probe_hit": 0, "passing_side": passing}


def test_matched_counts_tell_joint_hits_order_and_alignment_apart():
    from sb3_pair import count_waypoint_trip

    c = Counter()
    for t in (_trip("both", [1, 1], [10, 30], [1, -1], passing="left"),  # both hit, end 0 first, bar went left
              _trip("both", [1, 1], [40, 20], [1, -1], passing="right"),  # both hit, end 1 first
              _trip("both", [1, 0], [12, -1], [-1, 1], probe_side=-1, passing="right"),  # only end 0
              _trip("both", [0, 1], [-1, 7], [1, -1], passing=None),  # only end 1, no clean passage
              _trip("same", [1, 1], [9, 9], [1, 1], passing="left"),  # one shared spot: same decision
              _trip("none", [0, 0], [-1, -1], [0, 0], probe_side=-1, passing="left"),  # chance control: probe opposite
              _trip("end1", [0, 0], [-1, -1], [0, -1], probe_side=-1, passing="right", label="CLEAR")):
        count_waypoint_trip(c, t)
    assert (c["both_hit"], c["excl0"], c["excl1"], c["neither"]) == (3, 1, 1, 2)
    assert (c["first0"], c["first1"], c["first_same"]) == (2, 2, 1)  # exclusive: t1, t3 / t2, t4 / same
    assert c["passed"] == 5  # BLOCKED with a clean passage only (t4 none, t7 CLEAR)
    assert (c["aligned0"], c["opposite0"], c["aligned1"], c["opposite1"]) == (3, 1, 2, 2)
    assert (c["probe_aligned"], c["probe_opposite"]) == (3, 2)  # the probe is spot 0's side in every case


def test_end_of_run_eval_stores_per_trip_rows(models):
    from sb3_pair import count_waypoint_trip

    rows = json.loads((models["same"] / "eval.json").read_text())
    for r in rows:
        assert len(r["trips"]) == r["trials"]
        c = Counter()
        for t in r["trips"]:
            assert t["case"] == r["waypoint_case"] and t["label"] == r["cell"]
            assert len(t["spot_sides"]) == 2 and t["probe_side"] in (1, -1)
            count_waypoint_trip(c, t)
        assert c == Counter({k: v for k, v in r["waypoint"].items() if v})  # counts recomputable from the trips
        if r["waypoint_case"] == "same":
            assert all(t["spot_sides"] == [t["probe_side"]] * 2 for t in r["trips"])


def test_onepost_eval_rows_carry_both_spots_and_sides(models, tmp_path):
    out = tmp_path / "b.json"
    r = _run([sys.executable, "scripts/carry3d/onepost_eval.py", str(models["way"]), str(out), "--task", "postfloor",
              "--n", "2", "--workers", "1", "--modes", "both", "--waypoint-cases", "both", "none"])
    assert r.returncode == 0, r.stderr[-2000:]
    d = json.loads(out.read_text())
    for x in d["rows"]:
        if x["waypoint_case"] == "both":
            assert x["spot_sides"] == [x["probe_side"], -x["probe_side"]] and None not in x["spots"]
            assert x["spots"][0] == x["probe_spot"]
        else:
            assert x["spot_sides"] == [0, 0] and x["spots"] == [None, None]
    assert any("m_neither" in t or "m_both_hit" in t or "m_excl0" in t for t in d["summary"].values())
