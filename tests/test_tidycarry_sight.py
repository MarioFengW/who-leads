"""--sight-ranges: one obstacle sensing range per seat and trip."""

import dataclasses
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

from who_leads.envs.tidycarry.env import TidyCarryEnv
from who_leads.envs.tidycarry.obs import OBS_DIM
from who_leads.envs.tidycarry.params import Params
from who_leads.envs.tidycarry.scene import scene_from_seed

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts" / "tidycarry"))
import sight  # noqa: E402
import test_tidycarry_speed as sp  # noqa: E402
import train_ppo as tp  # noqa: E402
from test_tidycarry_adaptive import _parse, _train_source  # noqa: E402
from test_tidycarry_speed import _actions, _partner  # noqa: E402

short_trips = sp.short_trips  # the fixture: trips of at most 2 s
SLOTS = slice(29, OBS_DIM)


def _masked(env, r) -> np.ndarray:
    """The env's observation now, with one global range r."""
    keep = env.params
    env.params = dataclasses.replace(keep, obstacle_range=r)
    try:
        return env.observe()
    finally:
        env.params = keep


@pytest.mark.parametrize("task,seed", [("T1", 3), ("T4", 8), ("T8", 2)])
def test_per_robot_range_masks_like_the_global_range(task, seed):
    """Robot i's row with ranges (r0, r1) is, bit for bit, its row under the global range r_i, at
    reset and after steps; (4, 4) is the global 4 m."""
    env = TidyCarryEnv(task, Params(obstacle_range=(1.5, 6.0)))
    obs, _ = env.reset(scene=scene_from_seed(task, seed, env.params))
    rng = np.random.default_rng(seed)
    differs = 0
    for t in range(40):
        for i, r in enumerate((1.5, 6.0)):
            assert obs[i].tobytes() == _masked(env, r)[i].tobytes(), (t, i)
        assert env.observe().tobytes() == obs.tobytes()
        four = _masked(env, (4.0, 4.0))
        assert four.tobytes() == _masked(env, 4.0).tobytes()
        differs += int(not np.array_equal(_masked(env, 1.5)[:, SLOTS], _masked(env, 6.0)[:, SLOTS]))
        obs, *_ = env.step(rng.uniform(-0.3, 0.3, (2, 3)))
        if env.outcome is not None:
            break
    assert differs > 0  # the two ranges do mask different slots here


def test_ranges_refused():
    for bad in ("0", "-1", "4,nan", "inf", "a,b", ","):
        with pytest.raises(SystemExit, match="sight-ranges"):
            tp.check_partner_args(_parse(["--lanes", "2", "--sight-ranges", bad]))
    assert sight.parse(_parse(["--sight-ranges", "1,2.5,4"])) == [1.0, 2.5, 4.0]
    assert sight.parse(_parse([])) is None


def _check_rows(lane, rows: np.ndarray, seats: list[int]) -> None:
    """The lane's learner rows show, per seat, the env's observation under that seat's range."""
    for row, s in zip(rows, seats, strict=True):
        want = _masked(lane.env, lane.sight.seats[s])[s]
        assert row[:OBS_DIM].tobytes() == want.tobytes()


def test_self_play_seats_get_their_own_ranges(short_trips):
    a = _parse(["--scenes", "T1:0.5,T4:0.5", "--lanes", "1", "--sight-ranges", "1,2,6",
                "--seed", "3"])
    lane = tp.Lane(a, 0, None)
    obs = lane.reset()
    pairs = []
    for x in _actions(2, 500, seed=2):
        assert lane.env.params.obstacle_range == lane.sight.seats
        _check_rows(lane, obs, [0, 1])
        pairs.append(lane.sight.seats)
        obs, _, _, _, ep, _, _ = lane.step(x)
        if ep is not None:
            assert ep["sight"]["learner"] == ep["sight"]["seats"] == list(pairs[-1])
    trips = set(pairs)
    assert any(r0 != r1 for r0, r1 in trips) and len(trips) >= 4
    assert {r for p in trips for r in p} <= {1.0, 2.0, 6.0}


def test_partners_keep_their_range(tmp_path, short_trips):
    """A pool partner's seat gets the range of its run's cmd.txt (no range before spec v3, the
    run's own without cmd.txt); a scripted partner's seat gets this run's --obstacle-range."""
    pytest.importorskip("stable_baselines3")
    p25 = _partner(tmp_path / "p25", (0, 0), 1)
    cmd = Path(p25).parent / "cmd.txt"
    cmd.write_text("x\n" + json.dumps({"reader": 0, "reader_long": 0, "wrist_noise": "0.5,0.05",
                                       "obstacle_range": "2.5"}))
    old = _partner(tmp_path / "old", (0, 0), 2)  # a cmd.txt without wrist_noise: before spec v3
    bare = _partner(tmp_path / "bare", (0, 0), 3)
    (Path(bare).parent / "cmd.txt").unlink()
    a = _parse(["--scenes", "T1", "--lanes", "2", "--pool", f"p25={p25},old={old},bare={bare}",
                "--pool-lanes", "1", "--scripted", "firm,easy", "--scripted-lanes", "1",
                "--obstacle-range", "3", "--sight-ranges", "1,5", "--seed", "4"])
    want = {"p25": 2.5, "old": math.inf, "bare": 3.0}
    seen = set()
    for k in (0, 1):
        lane = tp.Lane(a, k, tp.lane_partners(a, k, tp.load_pool(a) if k == 0 else None))
        obs = lane.reset()
        for x in _actions(1, 400, seed=k):
            r = lane.sight.seats
            other = want[lane.partner[0]] if k == 0 else 3.0
            assert r[1 - lane.seat] == other and r[lane.seat] in (1.0, 5.0)
            _check_rows(lane, obs, [lane.seat])
            if k == 0:  # what the partner acted on: its row under its own range
                assert lane.pobs[1 - lane.seat, :OBS_DIM].tobytes() == \
                    _masked(lane.env, other)[1 - lane.seat].tobytes()
            seen.add((k, lane.partner[0]))
            seat = lane.seat
            obs, _, _, _, ep, _, _ = lane.step(x)
            if ep is not None:
                assert ep["sight"] == {"seats": list(r), "learner": [r[seat]]}
    assert {n for k, n in seen if k == 0} == set(want)


def test_outcomes_rows_count_trips_by_range(tmp_path):
    pytest.importorskip("stable_baselines3")
    flags = ["--lanes", "2", "--scenes", "empty-short", "--robot-steps", "768", "--log-every",
             "256"]
    plain = _train_source(tmp_path / "plain", flags).parent
    rows = [json.loads(x) for x in (plain / "outcomes.jsonl").read_text().splitlines()]
    assert all("by_sight" not in r for r in rows)
    run = _train_source(tmp_path / "sight", flags + ["--sight-ranges", "1,4"]).parent
    rows = [json.loads(x) for x in (run / "outcomes.jsonl").read_text().splitlines()]
    assert json.loads((run / "cmd.txt").read_text().split("\n", 1)[1])["sight_ranges"] == "1,4"
    for r in rows:
        assert sum(n for n, _ in r["by_sight"].values()) == 2 * r["episodes"]  # two seats each
        assert sum(n for n, _ in r["by_sight_pair"].values()) == r["episodes"]
        assert set(r["by_sight"]) <= {"1", "4"}
        assert set(r["by_sight_pair"]) <= {"1|1", "1|4", "4|4"}
    assert sum(r["episodes"] for r in rows) > 0


@pytest.mark.parametrize("task,seed", [("T1", 3), ("T4", 8)])
def test_single_view_observe_uses_its_own_seat(task, seed):
    """With a pair of different ranges, observe(robot_view(raw, i), ..., seat=i) is row i of
    observe_all, on a scene where the ranges mask different slots; a pair without the seat is
    refused (no silent broadcast), a scalar range needs no seat (the old call)."""
    from who_leads.envs.tidycarry.obs import observe, observe_all, observe_views, robot_view

    pair = Params(obstacle_range=(1.0, 4.0))
    env = TidyCarryEnv(task, pair)
    env.reset(scene=scene_from_seed(task, seed, pair))
    raw = env.raw_state()
    both = observe_all(raw, env.obs_space, pair)
    assert both[:, 29].any()  # obstacle slots present (robot 0 may see none within 1 m)
    for i in range(2):
        one = observe(robot_view(raw, i), env.obs_space, pair, seat=i)
        assert one.tobytes() == both[i].tobytes()
        assert one.tobytes() == _masked(env, (1.0, 4.0)[i])[i].tobytes()
    other = observe(robot_view(raw, 0), env.obs_space, pair, seat=1)  # robot 0 seen with 4 m
    assert not np.array_equal(other[SLOTS], both[0][SLOTS])
    with pytest.raises(ValueError, match="pair"):
        observe(robot_view(raw, 0), env.obs_space, pair)
    with pytest.raises(ValueError, match="pair"):
        observe_views([robot_view(raw, 0), robot_view(raw, 1)], env.obs_space, pair)
    for r in (4.0, None):
        p = Params(obstacle_range=r)
        assert observe(robot_view(raw, 1), env.obs_space, p).tobytes() == \
            observe_all(raw, env.obs_space, p)[1].tobytes()


# --- range 0 = blind, and --sight-pairs ---------------------------------------------------------


def _no_obstacles(scene):
    return dataclasses.replace(scene, obstacles=())


@pytest.mark.parametrize("task,seed", [("T1", 3), ("T4", 3), ("T8", 7), ("T8", 4)])
def test_range_zero_is_blind_walls_stay(task, seed):
    """Range 0 (global or one seat of a pair): every obstacle slot is gone, the walls are listed
    as in the same scene without obstacles at the spec v3 range (4 m), nearest first with no gap
    where an obstacle was; the other seat of a pair is untouched. Before, 0 masked every slot
    the base centre was not inside (walls included)."""
    from who_leads.envs.tidycarry.obs import BLIND_WALL_RANGE, ObsSpace, observe_all

    assert BLIND_WALL_RANGE == 4.0
    env = TidyCarryEnv(task, Params(obstacle_range=(0.0, 6.0)))
    obs, _ = env.reset(scene=scene_from_seed(task, seed, env.params))
    bare = ObsSpace.from_scene(_no_obstacles(env.scene))
    assert env.obs_space.n_walls == bare.n_walls == len(bare.center) >= 4
    rng = np.random.default_rng(seed)
    walls_seen = differs = 0
    for t in range(60):
        raw = env.raw_state()
        want = observe_all(raw, bare, dataclasses.replace(env.params, obstacle_range=4.0))
        g0 = observe_all(raw, env.obs_space, dataclasses.replace(env.params, obstacle_range=0.0))
        assert obs[0].tobytes() == want[0].tobytes() == g0[0].tobytes(), t
        assert obs[1].tobytes() == _masked(env, 6.0)[1].tobytes(), t
        assert g0[1].tobytes() == want[1].tobytes()
        slots = obs[0, 29:].reshape(8, 8)
        present = slots[:, 0] == 1
        assert not present[np.argmin(present):].any()  # no empty slot before a full one
        walls_seen += int(present.sum())
        differs += int(_masked(env, 4.0)[0].tobytes() != obs[0].tobytes())
        obs, *_ = env.step(rng.uniform(-0.3, 0.3, (2, 3)))
        if env.outcome is not None:
            break
    assert differs > 0  # an obstacle within 4 m was hidden from seat 0
    assert walls_seen > 0 or seed == 4  # T8 seed 4: no wall within 4 m at the start


def test_pairs_refused():
    for bad in ("4", "4:4", "4:4@0", "4:4@-1", "-1:4@1", "4:nan@1", "inf:4@1", "a:b@1",
                "4:4@1,", "4:4@1,0:4", "4:4@inf"):
        with pytest.raises(SystemExit, match="sight-pairs"):
            tp.check_partner_args(_parse(["--lanes", "2", f"--sight-pairs={bad}"]))
    with pytest.raises(SystemExit, match="cannot be combined"):
        tp.check_partner_args(_parse(["--lanes", "2", "--sight-pairs", "4:4@1",
                                      "--sight-ranges", "1,4"]))
    assert sight.parse_pairs(_parse(["--sight-pairs", "4:4@0.4,0:4@0.3,1.5:6@0.3"])) == \
        [(4.0, 4.0, 0.4), (0.0, 4.0, 0.3), (1.5, 6.0, 0.3)]
    assert sight.parse_pairs(_parse([])) is None
    import sampling

    assert sight.PAIRS_TAG not in (sight.SIGHT_TAG, sampling.SAMPLING_TAG)


PAIRS = "4:4@0.4,0:4@0.3,1.5:6@0.3"


def test_self_play_gets_a_listed_pair_in_random_order(short_trips):
    a = _parse(["--scenes", "T1:0.5,T4:0.5", "--lanes", "1", "--sight-pairs", PAIRS,
                "--self-mirror", "0.5", "--seed", "3"])
    lane = tp.Lane(a, 0, None)
    obs = lane.reset()
    seen, eps = [], []
    for x in _actions(2, 1500, seed=2):
        assert lane.env.params.obstacle_range == lane.sight.seats
        if lane.flip is None:  # a mirrored seat's row is the mirror of the env's
            _check_rows(lane, obs, [0, 1])
        seen.append(lane.sight.seats)
        obs, _, _, _, ep, _, _ = lane.step(x)
        if ep is not None:
            s = seen[-1]
            assert ep["sight"]["seats"] == ep["sight"]["learner"] == list(s)
            assert ep["sight"]["informed"] == (None if s[0] == s[1] else int(s[1] > s[0]))
            assert ep["sight"]["pair"] in ("4:4", "0:4", "1.5:6")
            assert sorted(s) == sorted(float(v) for v in ep["sight"]["pair"].split(":"))
            eps.append(ep)
    trips = set(seen)
    assert {(0.0, 4.0), (4.0, 0.0), (1.5, 6.0), (6.0, 1.5), (4.0, 4.0)} == trips
    counts = tp.by_pair_type(eps)
    assert sum(n for n, _ in counts.values()) == len(eps)


def test_pairs_do_not_move_any_other_draw(short_trips):
    """The pair draws come from their own generator: the scenes, seats, partners and mirror
    flips of a lane are those of the same lane without the option."""
    def trips(extra):
        a = _parse(["--scenes", "T1:0.5,T4:0.5", "--lanes", "2", "--scripted", "firm,easy",
                    "--scripted-lanes", "1", "--self-mirror", "0.5", "--seed", "5", *extra])
        out = []
        for k in (0, 1):
            lane = tp.Lane(a, k, tp.lane_partners(a, k, None))
            lane.reset()
            for x in _actions(2 if k == 1 else 1, 400, seed=k):
                out.append((k, lane.kind, lane.env.scene.seed, lane.seat, lane.flip,
                            lane.partner[0] if lane.partner else None))
                lane.step(x)
        return out

    assert trips([]) == trips(["--sight-pairs", PAIRS])


def test_one_learner_seat_draws_a_pair_value_partner_keeps_its_range(tmp_path, short_trips):
    pytest.importorskip("stable_baselines3")
    p25 = _partner(tmp_path / "p25", (0, 0), 1)
    cmd = Path(p25).parent / "cmd.txt"
    cmd.write_text("x\n" + json.dumps({"reader": 0, "reader_long": 0, "wrist_noise": "0.5,0.05",
                                       "obstacle_range": "2.5"}))
    a = _parse(["--scenes", "T1", "--lanes", "2", "--pool", f"p25={p25}", "--pool-lanes", "1",
                "--scripted", "firm,easy", "--scripted-lanes", "1", "--obstacle-range", "3",
                "--sight-pairs", "0:4@1,1.5:6@1", "--seed", "4"])
    for k, other, kind in ((0, 2.5, "pool"), (1, 3.0, "scripted")):
        lane = tp.Lane(a, k, tp.lane_partners(a, k, tp.load_pool(a) if k == 0 else None))
        obs = lane.reset()
        mine = set()
        for x in _actions(1, 600, seed=k):
            r = lane.sight.seats
            assert r[1 - lane.seat] == other and r[lane.seat] in (0.0, 4.0, 1.5, 6.0)
            _check_rows(lane, obs, [lane.seat])
            mine.add(r[lane.seat])
            seat = lane.seat
            obs, _, _, _, ep, _, _ = lane.step(x)
            if ep is not None:
                assert ep["sight"]["seats"] == list(r) and ep["sight"]["learner"] == [r[seat]]
                assert ep["sight"]["pair"] == f"{r[seat]:g}+{kind}"
                want = None if r[0] == r[1] else int(r[1] > r[0])
                assert ep["sight"]["informed"] == want
        assert mine == {0.0, 4.0, 1.5, 6.0}


def test_outcomes_rows_count_trips_by_pair_type(tmp_path):
    pytest.importorskip("stable_baselines3")
    flags = ["--lanes", "2", "--scenes", "empty-short", "--robot-steps", "768", "--log-every",
             "256"]
    run = _train_source(tmp_path / "pairs", flags + ["--sight-pairs", "0:4@1,4:4@1"]).parent
    rows = [json.loads(x) for x in (run / "outcomes.jsonl").read_text().splitlines()]
    for r in rows:
        assert sum(n for n, _ in r["by_sight_pairs"].values()) == r["episodes"]
        assert set(r["by_sight_pairs"]) <= {"0:4", "4:4"}
        assert all(0 <= ok <= n for n, ok in r["by_sight_pairs"].values())
        assert sum(n for n, _ in r["by_sight_pair"].values()) == r["episodes"]
    assert sum(r["episodes"] for r in rows) > 0


def test_huge_pair_weights_do_not_overflow(short_trips):
    """Weights 1e308 (finite, > 0) sum to inf; the draw probabilities are scaled by the largest
    weight first, so the lane draws as with equal weights."""
    pairs = sight.parse_pairs(_parse(["--sight-pairs", "0:4@1e308,4:4@1e308,1:6@5e307"]))
    assert np.allclose(sight.pair_probs(pairs), [0.4, 0.4, 0.2])
    a = _parse(["--scenes", "T1", "--lanes", "1", "--sight-pairs", "0:4@1e308,4:4@1e308",
                "--seed", "2"])
    lane = tp.Lane(a, 0, None)
    lane.reset()
    seen = set()
    for x in _actions(2, 300, seed=1):
        seen.add(lane.sight.seats)
        lane.step(x)
    assert seen <= {(0.0, 4.0), (4.0, 0.0), (4.0, 4.0)} and len(seen) >= 2


# --- --sight-pairs-pool-partner (arm H2b) -------------------------------------------------------


def test_pool_partner_refused_without_pairs():
    with pytest.raises(SystemExit, match="needs --sight-pairs"):
        tp.check_partner_args(_parse(["--lanes", "2", "--sight-pairs-pool-partner"]))
    with pytest.raises(SystemExit, match="needs --sight-pairs"):
        tp.check_partner_args(_parse(["--lanes", "2", "--sight-ranges", "1,4",
                                      "--sight-pairs-pool-partner"]))
    a = _parse(["--lanes", "2", "--sight-pairs", "0:4@1", "--sight-pairs-pool-partner"])
    tp.check_partner_args(a)
    assert a.sight_pairs_pool_partner and not _parse([]).sight_pairs_pool_partner


def _pool_trips(tmp_path, extra, pairs="0:4@1,1.5:6@1,4:4@1,6:0@1"):
    """Per decision of a pool lane, a scripted lane and a self-play lane (pool and self mirror
    on; fixed scene mix, default uniform pool sampling, no ramp): the learner's draws, both seats' ranges, the learner rows, and the trip records."""
    p4 = _partner(tmp_path / "p4", (0, 0), 1)
    (Path(p4).parent / "cmd.txt").write_text("x\n" + json.dumps(
        {"reader": 0, "reader_long": 0, "wrist_noise": "0.5,0.05", "obstacle_range": "4"}))
    a = _parse(["--scenes", "T1:0.5,T4:0.5", "--lanes", "3", "--pool", f"p4={p4}",
                "--pool-lanes", "1", "--scripted", "firm,easy", "--scripted-lanes", "1",
                "--pool-mirror", "0.5", "--self-mirror", "0.5", "--obstacle-range", "4",
                "--sight-pairs", pairs, "--seed", "6", *extra])
    from who_leads.envs.tidycarry.obs import ObsSpace, observe_all

    out = {0: [], 1: [], 2: []}
    for k in (0, 1, 2):
        lane = tp.Lane(a, k, tp.lane_partners(a, k, tp.load_pool(a) if k == 0 else None))
        obs = lane.reset()
        for x in _actions(2 if k == 2 else 1, 700, seed=k):
            seats = [0, 1] if k == 2 else [lane.seat]
            rows = None if lane.flip is not None else [obs[i][:OBS_DIM].tobytes()
                                                       for i in range(len(seats))]
            d = {"kind": lane.kind, "scene": lane.env.scene.seed, "seat": lane.seat,
                 "flip": lane.flip, "partner": lane.partner[0] if lane.partner else None,
                 "mirrored": getattr(lane, "mirrored", None), "seats": lane.sight.seats,
                 "rows": rows, "env_range": lane.env.params.obstacle_range}
            if k == 0:  # what the pool partner acts on, and its row under its own range
                env, s, r = lane.env, lane.seat, lane.sight.seats
                d["prow"] = lane.pobs[1 - s, :OBS_DIM].tobytes()
                d["want_row"] = _masked(env, r[s])[s].tobytes()
                d["want_prow"] = _masked(env, r[1 - s])[1 - s].tobytes()
                bare = ObsSpace.from_scene(_no_obstacles(env.scene))  # blind: walls only
                d["blind_prow"] = observe_all(env.raw_state(), bare, dataclasses.replace(
                    env.params, obstacle_range=4.0))[1 - s].tobytes()
            obs, _, _, _, ep, _, _ = lane.step(x)
            d["ep"] = ep
            out[k].append(d)
    return out


LEARNER_KEYS = ("kind", "scene", "seat", "flip", "partner", "mirrored")


def test_pool_partner_off_is_unchanged_and_on_moves_only_the_partner(tmp_path, short_trips):
    """Flag off: the records are those of the code without the flag (pool type "L+pool", the
    partner at its trained 4 m). Flag on, with a fixed scene mix and uniform pool sampling (the
    settings under which picks cannot depend on outcomes or trip lengths): every learner pick and
    the learner's range are the same trip for trip; the pool partner gets min(other value, 4); self-play and scripted lanes are
    identical (draws, ranges, rows, records)."""
    pytest.importorskip("stable_baselines3")
    a = _parse(["--scenes", "T1", "--sight-pairs", "0:4@1"])
    assert not a.ramp_from and a.partner_sampling == "uniform"  # what _pool_trips relies on
    off = _pool_trips(tmp_path / "off", [])
    on = _pool_trips(tmp_path / "on", ["--sight-pairs-pool-partner"])
    for k in (1, 2):
        assert len(off[k]) == len(on[k])
        for f, n in zip(off[k], on[k], strict=True):
            assert [f[x] for x in LEARNER_KEYS] == [n[x] for x in LEARNER_KEYS]
            assert f["seats"] == n["seats"] and f["rows"] == n["rows"]
            assert (f["ep"] is None) == (n["ep"] is None)
            if f["ep"] is not None:
                assert f["ep"]["sight"] == n["ep"]["sight"]
    # pool lane: a blind partner moves differently, so trips end at other decisions; compare
    # trip by trip (each trip's first decision)
    starts = [[d for i, d in enumerate(off[0]) if i == 0 or off[0][i - 1]["ep"] is not None],
              [d for i, d in enumerate(on[0]) if i == 0 or on[0][i - 1]["ep"] is not None]]
    n_trips = min(map(len, starts))
    assert n_trips >= 20
    moved = 0
    for f, n in zip(starts[0][:n_trips], starts[1][:n_trips], strict=True):
        assert [f[x] for x in LEARNER_KEYS] == [n[x] for x in LEARNER_KEYS]
        s = f["seat"]
        assert f["seats"][s] == n["seats"][s] and f["seats"][1 - s] == 4.0
        moved += int(n["seats"][1 - s] != 4.0)
    assert moved > 0
    for f in off[0]:
        if f["ep"] is not None:
            s = f["seats"]
            assert f["ep"]["sight"]["pair"] == f"{s[f['seat']]:g}+pool"
            assert f["ep"]["sight"]["seats"] == list(s)


def test_pool_partner_gets_the_other_value_capped(tmp_path, short_trips):
    """Pairs 0:4, 1.5:6, 4:4, 6:0 against a 4 m-trained partner: the partner plays the other
    value capped at 4 (0, 1.5, 4 as drawn, 6 as 4); the record's seats, informed seat and pair
    type ("L+poolP") follow the actual ranges; a blind partner's row has no obstacle slot."""
    pytest.importorskip("stable_baselines3")
    other = {0.0: (4.0, 6.0), 4.0: (0.0, 4.0), 1.5: (6.0,), 6.0: (1.5, 0.0)}
    seen, types, blind_rows = set(), set(), 0
    for d in _pool_trips(tmp_path, ["--sight-pairs-pool-partner"])[0]:
        s, r = d["seat"], d["seats"]
        mine, theirs = r[s], r[1 - s]
        assert theirs in {min(v, 4.0) for v in other[mine]}
        seen.add((mine, theirs))
        assert d["env_range"] == r
        if d["rows"] is not None:
            assert d["rows"][0] == d["want_row"]
        if d["mirrored"] is False:
            assert d["prow"] == d["want_prow"]
            if theirs == 0.0:
                assert d["prow"] == d["blind_prow"]
                blind_rows += 1
        if d["ep"] is not None:
            st = d["ep"]["sight"]
            assert st["seats"] == list(r) and st["learner"] == [mine]
            assert st["informed"] == (None if r[0] == r[1] else int(r[1] > r[0]))
            assert st["pair"] == f"{mine:g}+pool{theirs:g}"
            types.add(st["pair"])
    assert seen == {(0.0, 4.0), (4.0, 0.0), (4.0, 4.0), (1.5, 4.0), (6.0, 1.5), (6.0, 0.0)}
    assert {"4+pool0", "1.5+pool4", "0+pool4"} <= types
    assert blind_rows > 0


def test_pool_partner_flag_in_cmd_txt(tmp_path):
    pytest.importorskip("stable_baselines3")
    flags = ["--lanes", "2", "--scenes", "empty-short", "--robot-steps", "512", "--log-every",
             "256", "--sight-pairs", "0:4@1,4:4@1"]
    for extra, want in (([], False), (["--sight-pairs-pool-partner"], True)):
        run = _train_source(tmp_path / str(want), flags + extra).parent
        cfg = json.loads((run / "cmd.txt").read_text().split("\n", 1)[1])
        assert cfg["sight_pairs_pool_partner"] is want
