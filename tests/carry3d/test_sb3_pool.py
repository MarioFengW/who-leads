"""sb3_pair --partner pool (scripts/carry3d/sb3_pool.py): per-partner inputs and normalizer, mirrored partners,
learner seat, block mechanics, the pool success split, flag guards and a short symmetric pool run."""
import copy
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, "scripts/carry3d")
import onepost_cross_eval as ce  # noqa: E402
import sb3_pair  # noqa: E402
import sb3_pool  # noqa: E402
from sb3_pair import PairEnv, RobotVecEnv  # noqa: E402

from cocarry import onepost as op  # noqa: E402
from cocarry.doorway import mirror_doorway_observation  # noqa: E402
from cocarry.env import FRAME_SIZE  # noqa: E402
from cocarry.sidetold import SIDE_INDEX  # noqa: E402

TRAIN = dict(task="onepost", trip_progress=True, route_progress=True, route_margin=0.70)


def _save_model(folder: Path, pgf=False, seed=0, waypoint=None):
    """A saved One-Post model (random weights, scaled so actions are not ~0) with a non-trivial normalizer."""
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

    folder.mkdir(parents=True)
    venv = VecNormalize(RobotVecEnv(DummyVecEnv([lambda: PairEnv(0, 4.8, 0.25, 1.0, task="onepost",
                                                                 post_goal_frame=pgf)])))
    sb3_pair.set_obs_features(venv, pgf, False)
    sb3_pair.set_action_hold(venv, 1)
    rng = np.random.default_rng(seed)
    venv.obs_rms.mean = rng.normal(size=venv.obs_rms.mean.shape) * 0.1
    venv.obs_rms.var = rng.uniform(0.5, 2.0, venv.obs_rms.var.shape)
    if waypoint is not None:  # dict of set_waypoint keyword arguments (bonus 5, default shares)
        sb3_pair.set_waypoint(venv, 5.0, (0.25, 0.25, 0.25, 0.25), **waypoint)
    model = PPO("MlpPolicy", venv, n_steps=64, batch_size=64, seed=seed, device="cpu",
                policy_kwargs={"net_arch": [32, 32]})
    import torch
    with torch.no_grad():
        model.policy.action_net.weight.mul_(100.0)
    model.save(folder / "model.zip")
    venv.save(str(folder / "vecnormalize.pkl"))
    return str(folder)


@pytest.fixture(scope="module")
def saved(tmp_path_factory):
    root = tmp_path_factory.mktemp("partners")
    return {"plain": _save_model(root / "plain", pgf=False, seed=1),
            "pgf": _save_model(root / "pgf", pgf=True, seed=2),
            "learner": _save_model(root / "learner", pgf=False, seed=3)}


def _frame(seed=0):
    f = np.random.default_rng(seed).normal(size=FRAME_SIZE).astype(np.float32)
    f[op.GOAL_FRAME_SLOT] = 0.0
    f[op.LOOKAHEAD_SLOT] = 0.0
    return f


def test_partner_frame_inputs_per_partner():
    f = _frame()
    f[SIDE_INDEX] = 0.7  # a side value in the shared row never reaches a partner
    pgf = sb3_pool.partner_frame(SimpleNamespace(post_goal_frame=True, lookahead=False), f)
    np.testing.assert_array_equal(pgf[op.GOAL_FRAME_SLOT], op.post_goal_frame_slot(f))
    assert pgf[op.GOAL_FRAME_SLOT][0] == 1.0 and pgf[SIDE_INDEX] == 0.0
    plain = sb3_pool.partner_frame(SimpleNamespace(post_goal_frame=False, lookahead=False), f)
    assert not plain[op.GOAL_FRAME_SLOT].any() and not plain[op.LOOKAHEAD_SLOT].any() and plain[SIDE_INDEX] == 0.0
    rest = np.ones(FRAME_SIZE, bool)
    rest[op.GOAL_FRAME_SLOT] = rest[op.LOOKAHEAD_SLOT] = False
    rest[SIDE_INDEX] = False
    from cocarry.waypoint import WAYPOINT_SLOT
    rest[WAYPOINT_SLOT] = False  # slot 6 (always 0 in real frames) is zeroed for partners trained without it
    assert not pgf[WAYPOINT_SLOT].any() and not plain[WAYPOINT_SLOT].any()
    np.testing.assert_array_equal(pgf[rest], f[rest])
    np.testing.assert_array_equal(plain[rest], f[rest])
    dirty = f.copy()
    dirty[op.GOAL_FRAME_SLOT] = 5.0  # a learner trained with pgf: a plain partner reads zeros there
    assert not sb3_pool.partner_frame(SimpleNamespace(post_goal_frame=False, lookahead=False),
                                      dirty)[op.GOAL_FRAME_SLOT].any()
    with pytest.raises(ValueError):
        sb3_pool.partner_frame(SimpleNamespace(post_goal_frame=False, lookahead=True), f)


def _lane(pair, agents, names=None, block=1, seed=0):
    return sb3_pool.PoolLaneEnv(pair, seed, names or [f"p{i}" for i in range(len(agents))], agents, block=block)


def test_pgf_and_lookahead_inputs_match_pairenv_training_rows():
    """From the learner's plain lane, a pgf + lookahead partner gets exactly the newest frame PairEnv(post_goal_frame,
    lookahead) writes in training, at reset and after steps, for either partner end."""
    agent = SimpleNamespace(post_goal_frame=True, lookahead=True, action_hold=1, mirror=False)
    for learner in (0, 1):
        plain = PairEnv(11, 4.8, 0.25, 1.0, **TRAIN)
        feat = PairEnv(11, 4.8, 0.25, 1.0, post_goal_frame=True, lookahead=True, **TRAIN)
        lane = _lane(plain, [agent])
        lane._new_block()
        lane.learner = learner
        lane._pair_obs, _ = plain.reset()
        want, _ = feat.reset()
        rng = np.random.default_rng(learner)
        for _ in range(25):
            end = 1 - learner
            got = lane.partner_input()
            np.testing.assert_allclose(got, want[end].reshape(-1, FRAME_SIZE)[-1], atol=1e-6)
            acts = rng.uniform(-1, 1, (2, 3)).astype(np.float32)
            lane._pair_obs, *_ = plain.step(acts)
            want, *_ = feat.step(acts)


def test_partner_acts_as_in_cross_eval_with_own_normalizer(saved):
    """A pool lane gives the same actions, step by step, as onepost_cross_eval's CrossSeat on a twin lane: the
    partner (pgf, own normalizer), as-is and mirrored, the learner at either end."""
    import sb3_stranger_eval as se

    names, agents = sb3_pool.load_partners([saved["pgf"]])
    learner = se.load(saved["learner"])
    assert agents[0].post_goal_frame and not learner.post_goal_frame
    for end in (0, 1):
        for mirror in (False, True):
            lane = _lane(PairEnv(21, 4.8, 0.25, 1.0, **TRAIN), agents)
            twin = PairEnv(21, 4.8, 0.25, 1.0, **TRAIN)
            lane._new_block()
            lane.learner, lane.mirror, lane.carry = end, mirror, 0
            obs = lane._start_carry()
            tobs, _ = twin.reset()
            partner = copy.copy(agents[0])
            partner.mirror = mirror
            seats = {end: ce.CrossSeat(learner), 1 - end: ce.CrossSeat(partner)}
            lseat = se.Seat(learner)
            for _ in range(40):
                np.testing.assert_array_equal(obs, tobs[end])  # the learner's input is its own unchanged row
                a = lseat.act(obs, se.time_left(lane.pair))
                want = np.stack([seats[e].act(tobs[e], se.time_left(twin)) for e in range(2)])
                np.testing.assert_array_equal(a, want[end])
                got_partner = lane.partner_action()
                np.testing.assert_array_equal(got_partner, want[1 - end])
                lane.partner_action = lambda p=got_partner: p  # the action just checked
                obs, r, term, trunc, info = lane.step(a)
                del lane.partner_action
                tobs, tr, tterm, ttrunc, tinfo = twin.step(want)
                assert r == tr and term == tterm and trunc == ttrunc
                if term or trunc:
                    assert info["outcome"] == tinfo["outcome"] and info["learner_end"] == end
                    break


def test_mirrored_partner_input_and_action(saved):
    """Mirrored partner: its model sees its OWN normalizer applied to the mirrored history (pgf written before the
    mirror), and its action comes back as (vx, -vy, -w)."""
    names, agents = sb3_pool.load_partners([saved["pgf"]])
    lane = _lane(PairEnv(31, 4.8, 0.25, 1.0, **TRAIN), agents)
    lane._new_block()
    lane.learner, lane.mirror, lane.carry = 1, True, 0
    lane._start_carry()
    partner = lane.partner
    assert partner.mirror and not lane.agents[0][0].mirror
    seen = []

    def predict(x, deterministic=True):
        seen.append((np.array(x), deterministic))
        return np.array([0.3, 0.4, -0.5], np.float32), None

    partner.model = SimpleNamespace(predict=predict, policy=partner.model.policy)
    a = lane.partner_action()
    np.testing.assert_allclose(a, [0.3, -0.4, 0.5])
    newest = lane._pair_obs[0].reshape(-1, FRAME_SIZE)[-1]
    own = sb3_pool.partner_frame(partner, newest)
    hist = np.repeat(own[None], 4, axis=0)  # first decision: the first frame repeated
    want = partner.venv.normalize_obs(mirror_doorway_observation(hist).ravel())
    np.testing.assert_allclose(seen[0][0], want, atol=1e-6)
    assert seen[0][1] is True  # deterministic partners
    assert mirror_doorway_observation(own)[op.GOAL_FRAME_SLOT][3] == -own[op.GOAL_FRAME_SLOT][3]


class _StubPair:
    """A PairEnv stand-in: rows tell the ends apart; records the (2, 3) actions; episode ends every 3 steps."""

    def __init__(self):
        self.observation_space = SimpleNamespace(shape=(2, 2 * FRAME_SIZE))
        self.action_hold, self.acts, self.t = 1, [], 0

    def _obs(self):
        return np.stack([np.full(2 * FRAME_SIZE, 10.0 + self.t), np.full(2 * FRAME_SIZE, 20.0 + self.t)])

    def reset(self):
        self.t = 0
        return self._obs(), {}

    def step(self, acts):
        self.acts.append(np.array(acts))
        self.t += 1
        done = self.t % 3 == 0
        return self._obs(), 1.0, done, False, ({"outcome": "success"} if done else {})


def test_learner_seat_block_and_draws():
    agents = [SimpleNamespace(post_goal_frame=False, lookahead=False, action_hold=1) for _ in range(3)]
    pair = _StubPair()
    lane = _lane(pair, agents, names=["a", "b", "c"], block=2, seed=5)
    lane.partner_action = lambda: np.array([9.0, 9.0, 9.0], np.float32)
    ends, mirrors, partners = [], [], []
    for _ in range(200):
        obs, _ = lane.reset()
        ends.append(lane.learner)
        mirrors.append(lane.mirror)
        partners.append(lane.partner_idx)
        assert obs[0] == (10.0 if lane.learner == 0 else 20.0)  # the learner's own row
    assert set(ends) == {0, 1} and set(partners) == {0, 1, 2} and 0.35 < np.mean(mirrors) < 0.65
    obs, _ = lane.reset()
    dones, infos = [], []
    for _ in range(6):
        obs, r, term, trunc, info = lane.step(np.array([1.0, 2.0, 3.0], np.float32))
        acts = pair.acts[-1]
        np.testing.assert_array_equal(acts[lane.learner], [1.0, 2.0, 3.0])
        np.testing.assert_array_equal(acts[1 - lane.learner], [9.0, 9.0, 9.0])
        dones.append(term or trunc)
        if info:
            infos.append(info)
    assert dones == [False, False, False, False, False, True]  # block 2: the first carry's end is hidden
    assert [i["carry"] for i in infos] == [1, 2]
    assert all(i["partner"] == ["a", "b", "c"][lane.partner_idx] and i["learner_end"] == lane.learner for i in infos)


def test_action_hold_mismatch_refused():
    agent = SimpleNamespace(post_goal_frame=False, lookahead=False, action_hold=2)
    with pytest.raises(ValueError):
        _lane(_StubPair(), [agent])


def test_ramp_counts_learner_steps():
    """Default (self-play) schedules count 2 robot-steps per lane decision; pool lanes count 1."""
    kw = dict(task="onepost", blocked_share=0.1, blocked_share_ramp=800, lanes=4)
    sp, pool = PairEnv(0, 4.8, 0.25, 1.0, **kw), PairEnv(0, 4.8, 0.25, 1.0, learners_per_lane=1, **kw)
    sp.decisions = pool.decisions = 50
    assert sp.current_blocked_share() == pytest.approx(0.1 + 0.4 * 0.5)
    assert pool.current_blocked_share() == pytest.approx(0.1 + 0.4 * 0.25)


def test_outcome_log_pool_split_and_default_unchanged(tmp_path):
    infos = [{"outcome": "success", "partner": "a", "mirror": 0, "learner_end": 1},
             {"outcome": "collision", "partner": "b", "mirror": 1, "learner_end": 1}, {}]
    rows = {}
    for pool in (None, ["a", "b"]):
        log = sb3_pair.OutcomeLog(tmp_path / f"{pool}.jsonl", pool=pool)
        log.locals = {"infos": infos}
        log.num_timesteps = 10
        log.model = SimpleNamespace(logger=SimpleNamespace(record=lambda *a, **k: None))
        log._on_step()
        log._on_rollout_end()
        rows[bool(pool)] = json.loads((tmp_path / f"{pool}.jsonl").read_text())
    assert "pool" not in rows[False] and set(rows[False]) == {"robot_steps", "elapsed_s", "episodes", "success",
                                                              "collision", "timeout", "detach", "drop"}
    assert rows[True]["pool"] == {"a": [1, 1], "b": [1, 0], "mirror0": [1, 1], "mirror1": [1, 0],
                                  "end0": [0, 0], "end1": [2, 1]}


def _run(args, timeout=600):
    return subprocess.run([sys.executable, "scripts/carry3d/sb3_pair.py", *args], capture_output=True, text=True,
                          timeout=timeout)


def test_pool_flag_guards(tmp_path, saved):
    out = ["--output-dir", str(tmp_path / "x")]
    for extra in (["--partner-specs", saved["plain"]], ["--block", "2"],
                  ["--partner", "pool", "--task", "onepost"],
                  ["--partner", "pool", "--partner-specs", saved["plain"]],  # open floor
                  ["--partner", "pool", "--task", "onepost", "--partner-specs", saved["plain"],
                   "--both-informed-frac", "0.5"],
                  ["--partner", "pool", "--task", "onepost", "--partner-specs", saved["plain"], "--side-told", "0.5"],
                  ["--partner", "pool", "--task", "onepost", "--partner-specs", saved["plain"], "--blank-parked"],
                  ["--partner", "pool", "--task", "onepost", "--partner-specs", saved["plain"] + "@mirror"],
                  ["--partner", "pool", "--task", "onepost", "--partner-specs", str(tmp_path / "missing")]):
        r = _run(out + extra, timeout=120)
        assert r.returncode != 0 and "Traceback" not in r.stderr, (extra, r.stderr[-600:])


def test_symmetric_pool_runs_a_few_updates(tmp_path, saved):
    run = tmp_path / "run"
    r = _run(["--output-dir", str(run), "--in-process", "--symmetric", "--task", "onepost",
              "--both-informed-frac", "1.0", "--trip-progress", "--route-progress", "--route-margin", "0.70",
              "--lanes", "2", "--n-steps", "64", "--batch-size", "64", "--robot-steps", "384",
              "--blocked-share", "0.125", "--blocked-share-ramp", "1000", "--checkpoint-every", "128",
              "--eval-scenes", "1", "--eval-modes", "both", "--partner", "pool",
              "--partner-specs", f"P={saved['plain']}", f"G={saved['pgf']}"])
    assert r.returncode == 0, r.stderr[-3000:]
    rows = [json.loads(x) for x in (run / "outcomes.jsonl").read_text().splitlines()]
    assert len(rows) == 3 and [x["robot_steps"] for x in rows] == [128, 256, 384]  # 2 learner envs, not 4
    assert all(set(x["pool"]) == {"P", "G", "mirror0", "mirror1", "end0", "end1"} for x in rows)
    assert all(sum(x["pool"][k][0] for k in ("P", "G")) == x["episodes"] for x in rows)
    manifest = json.loads((run / "pool_partners.json").read_text())
    assert [p["name"] for p in manifest["partners"]] == ["P", "G"]
    assert [p["post_goal_frame"] for p in manifest["partners"]] == [False, True]
    assert (run / "checkpoints" / "model_384_steps.zip").is_file() and (run / "model.zip").is_file()
    assert sb3_pair.saved_symmetric(run / "model.zip")


# --- review finding 2: partners' waypoint inputs are checked against the lane before training ------------------

def _waypoint_partner(saved, tmp_path, done_flag=False):
    """A saved One-Post partner (--post-goal-frame) that reads a visible waypoint (optionally the done flag)."""
    return _save_model(tmp_path / ("way_done" if done_flag else "way"), pgf=True, seed=4,
                       waypoint={"done_flag": done_flag})


def test_incompatible_waypoint_partners_are_refused_up_front(saved, tmp_path):
    from sb3_stranger_eval import load

    plain, way, done = load(saved["plain"]), load(_waypoint_partner(saved, tmp_path)), \
        load(_waypoint_partner(saved, tmp_path, done_flag=True))
    assert way.waypoint and not way.waypoint_done_flag and done.waypoint_done_flag
    wp_kw = dict(waypoint_bonus=5.0, post_goal_frame=True)
    bad = [(dict(), [plain, way]),  # a waypoint reader on a lane without the waypoint (mixed pool)
           (dict(**wp_kw, waypoint_hidden=True), [plain, way]),  # ... or with it hidden (it would read zeros)
           (dict(**wp_kw), [plain, done])]  # a done-flag reader on a lane without --waypoint-done-flag
    for kw, agents in bad:
        with pytest.raises(ValueError):
            _lane(PairEnv(21, 4.8, 0.25, 1.0, **TRAIN, **kw), agents)
    # compatible controls: accepted, and a carry starts
    for kw, agents in ((dict(**wp_kw), [plain, way]), (dict(**wp_kw, waypoint_done_flag=True), [plain, way, done]),
                       (dict(), [plain])):
        lane = _lane(PairEnv(21, 4.8, 0.25, 1.0, **TRAIN, **kw), agents)
        lane.reset()


def test_prepare_refuses_an_incompatible_partner_before_workers(saved, tmp_path):
    way = _waypoint_partner(saved, tmp_path)
    args = SimpleNamespace(partner_specs=[f"P={saved['plain']}", f"W={way}"], action_hold=1, block=1, lanes=2,
                           waypoint_bonus=None, waypoint_hidden=False, waypoint_done_flag=False)
    with pytest.raises(SystemExit, match="waypoint"):
        sb3_pool.prepare(args, tmp_path)
    args.waypoint_bonus = 5.0
    assert sb3_pool.prepare(args, tmp_path) == ["P", "W"]
    args.waypoint_hidden = True
    with pytest.raises(SystemExit, match="hidden"):
        sb3_pool.prepare(args, tmp_path)
