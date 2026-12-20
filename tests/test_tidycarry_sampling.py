"""--partner-sampling failure / --sampling-floor: failure-weighted partner draws per lane."""

import csv
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts" / "tidycarry"))
import sampling  # noqa: E402
import test_tidycarry_speed as sp  # noqa: E402
import train_ppo as tp  # noqa: E402
from test_tidycarry_adaptive import _parse, _train_source  # noqa: E402
from test_tidycarry_speed import _actions, _partner, _same  # noqa: E402

short_trips = sp.short_trips  # the fixture: trips of at most 2 s

SCRIPTED = ["--scenes", "T1:0.5,empty-short:0.5", "--lanes", "3", "--scripted",
            "easy:2,firm:2,mild:1,changer:1,wrong:1", "--scripted-lanes", "2", "--seed", "2"]


def _run(lane, acts):
    out = [lane.reset()]
    for x in acts:
        out.append(lane.step(x))
    return out


def test_failing_partner_is_drawn_more_often_and_the_floor_holds():
    s = sampling.FailureSampler(["bad", "good", "mid"], [1, 1, 2], 0.1, seed=0, lane=0)
    assert np.allclose(s.probs(), [0.25, 0.25, 0.5])  # all at START: the prior
    for _ in range(300):
        s.update(0, False)
        s.update(1, True)
    assert s.s[0] < 1e-6 and s.s[1] > 1 - 1e-6
    p = s.probs()
    w = np.array([1.0, 0.1, 2 * 0.5])  # prior x max(1 - s, floor)
    assert np.allclose(p, w / w.sum())
    draws = np.bincount([s.draw() for _ in range(4000)], minlength=3) / 4000
    assert draws[0] > 5 * draws[1] and abs(draws[1] - p[1]) < 0.02
    s.s[:] = 1.0  # every partner always succeeds: the floor, times the prior, decides
    assert np.allclose(s.probs(), [0.25, 0.25, 0.5])


def test_sampling_generator_is_its_own_stream():
    a, b = sampling.sampling_rng(3, 0).random(4), sampling.sampling_rng(3, 1).random(4)
    assert not np.array_equal(a, b)
    for key in ([3, 0], [3, 0, 77], [3, 1], [3, 1, 77]):
        assert not np.array_equal(a, np.random.default_rng(key).random(4))
    from who_leads.envs.tidycarry.guess import shuffle_rng

    assert not np.array_equal(a, shuffle_rng(3).random(4))


def test_uniform_flags_give_the_same_lane(short_trips):
    """--partner-sampling uniform with any floor is the lane without the flags, bit for bit."""
    acts = _actions(1, 400, seed=4)
    base = _parse(SCRIPTED)
    flags = _parse(SCRIPTED + ["--partner-sampling", "uniform", "--sampling-floor", "0.3"])
    old = _run(tp.Lane(base, 1, tp.lane_partners(base, 1, None)), acts)
    new = _run(tp.Lane(flags, 1, tp.lane_partners(flags, 1, None)), acts)
    assert all(_same(x, y) for x, y in zip(old, new, strict=True))
    assert sum(x[4] is not None for x in old[1:]) >= 8
    assert all("sampling" not in x[4] for x in old[1:] if x[4])


def test_failure_lane_updates_and_logs_its_partners(short_trips):
    """Each finished trip moves the drawn partner's s_p toward the trip's outcome and the trip
    record carries the lane's state."""
    a = _parse(SCRIPTED + ["--partner-sampling", "failure", "--sampling-floor", "0.2"])
    lane = tp.Lane(a, 1, tp.lane_partners(a, 1, None))
    lane.reset()
    s = sampling.START * np.ones(5)
    trips = 0
    for x in _actions(1, 600, seed=5):
        i = lane.partner_i
        out = lane.step(x)
        if out[4] is not None:
            trips += 1
            ep = out[4]
            s[i] = (1 - sampling.ALPHA) * s[i] + sampling.ALPHA * (ep["outcome"] == "success")
            st = ep["sampling"]
            assert st["lane"] == 1 and np.allclose(st["s"], s)
            assert ep["kind"].endswith(st["names"][i])
            w = lane.weights * np.maximum(1 - s, 0.2)
            assert np.allclose(st["p"], w / w.sum())
    assert trips >= 8


def test_pool_lane_keeps_its_seat_and_mirror_draws(tmp_path, short_trips):
    """In a pool lane the failure draw leaves the seat and mirror draws of the uniform run."""
    pytest.importorskip("stable_baselines3")
    pool = ",".join(f"{n}={_partner(tmp_path / n, (0, 0), k)}" for k, n in enumerate("abc"))
    argv = ["--scenes", "T1:0.5,empty-short:0.5", "--lanes", "2", "--pool", pool,
            "--pool-lanes", "1", "--pool-mirror", "0.5", "--seed", "1"]
    draws = []
    for extra in ([], ["--partner-sampling", "failure"]):
        a = _parse(argv + extra)
        lane = tp.Lane(a, 0, tp.lane_partners(a, 0, tp.load_pool(a)))
        lane.reset()
        got = [(lane.seat, lane.mirrored, lane.partner_i)]
        for x in _actions(1, 400, seed=6):
            if lane.step(x)[4] is not None:
                got.append((lane.seat, lane.mirrored, lane.partner_i))
        draws.append(got)
    n = min(map(len, draws))  # trips last differently with other partners: compare trip by trip
    assert n >= 8
    assert [d[:2] for d in draws[0][:n]] == [d[:2] for d in draws[1][:n]]
    assert [d[2] for d in draws[0][:n]] != [d[2] for d in draws[1][:n]]


@pytest.mark.parametrize("bad,msg", [(["--sampling-floor", "0"], "sampling-floor"),
                                     (["--sampling-floor", "1.5"], "sampling-floor"),
                                     (["--sampling-floor", "nan"], "sampling-floor"),
                                     (["--partner-sampling", "failure"], "pool or scripted")])
def test_bad_sampling_settings_refused(bad, msg):
    with pytest.raises(SystemExit, match=msg):
        tp.check_partner_args(_parse(["--lanes", "2"] + bad))


def test_progress_logs_sampling_only_with_failure(tmp_path):
    pytest.importorskip("stable_baselines3")
    flags = ["--lanes", "2", "--scenes", "empty-short", "--scripted", "easy:2,firm",
             "--scripted-lanes", "1", "--robot-steps", "384"]

    def header(run):
        with open(run / "progress.csv") as f:
            return list(csv.DictReader(f))

    plain = header(_train_source(tmp_path / "u", flags).parent)
    assert not any(k.startswith("sampling/") for k in plain[0])
    rows = header(_train_source(tmp_path / "f", flags + ["--partner-sampling", "failure"]).parent)
    cols = {"sampling/s/s:easy", "sampling/p/s:easy", "sampling/s/s:firm", "sampling/p/s:firm"}
    assert cols <= set(rows[0])
    for r in rows:
        assert abs(float(r["sampling/p/s:easy"]) + float(r["sampling/p/s:firm"]) - 1) < 1e-9
    assert float(rows[0]["sampling/s/s:easy"]) == sampling.START
