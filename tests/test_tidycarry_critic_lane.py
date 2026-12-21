"""--critic-lane (critic_lane.py, who_leads.envs.tidycarry.critic; team proposal B2): a critic that
knows the lane, an actor and saved models that do not change."""

import argparse
import json
import pickle
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch as th

from who_leads.envs.tidycarry.partners import STYLES, Scripted

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "tidycarry"))
import critic_lane as cl  # noqa: E402
import train_ppo as tp  # noqa: E402

TRAIN = Path(tp.__file__)
K = len(cl.LANE_KINDS)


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


def _stream(a, lane, steps, partners=None):
    ln = tp.Lane(a, lane, partners if partners is not None else tp.lane_partners(a, lane, None))
    rng = np.random.default_rng(lane)
    seats = 1 if ln.partners else 2
    out = [(ln.reset(), None)]
    for _ in range(steps):
        out.append((ln.step(rng.uniform(-1, 1, (seats, 3)).astype(np.float32)),
                    cl.privileged(ln) if ln.critic else None))
    return out


# --- the privileged numbers -------------------------------------------------------------------


def _lane(partners=None, scripted=False, flip=None, mirrored=False, seat=0, partner=None,
          rng=4.0):
    return SimpleNamespace(partners=partners, scripted=scripted, flip=flip, mirrored=mirrored,
                           seat=seat, partner=partner,
                           env=SimpleNamespace(params=SimpleNamespace(obstacle_range=rng)))


def test_privileged_rows():
    assert cl.PRIV_DIM == K + len(STYLES) + 3
    rows = cl.privileged(_lane())
    assert rows.shape == (2, cl.PRIV_DIM) and rows.dtype == np.float32
    assert rows[:, 0].tolist() == [1, 1] and rows[:, 1:K + len(STYLES) + 1].sum() == 0
    assert rows[:, -2:].tolist() == [[1.0, 1.0], [1.0, 1.0]]  # 4 m / 4
    rows = cl.privileged(_lane(flip=1, rng=(0.0, float("inf"))))
    assert rows[:, 1].tolist() == [1, 1]  # self-mirror, both seats
    assert rows[:, -2:].tolist() == [[0.0, 2.0], [2.0, 0.0]]  # own, then the other seat's
    assert cl.privileged(_lane(rng=None))[0, -1] == 2.0  # no limit = 8 m
    assert cl.privileged(_lane(rng=12.0))[0, -1] == 2.0  # capped at 8 m
    sp = Scripted("offby")
    sp.compliance = 0.37
    rows = cl.privileged(_lane(partners=[("s:offby", sp, 1.0)], scripted=True, seat=1,
                               partner=("s:offby", sp, 1.0), rng=(1.5, 4.0)))
    assert rows.shape == (1, cl.PRIV_DIM) and rows[0, 4] == 1  # scripted
    assert rows[0, K + STYLES.index("offby")] == 1 and rows[0, K:K + len(STYLES)].sum() == 1
    assert rows[0, K + len(STYLES)] == pytest.approx(0.37)
    assert rows[0, -2:].tolist() == [1.0, 0.375]  # seat 1's own range first
    pool = [("p", None, None)]
    assert cl.privileged(_lane(partners=pool, partner=pool[0]))[0, 2] == 1
    assert cl.privileged(_lane(partners=pool, partner=pool[0], mirrored=True))[0, 3] == 1


# --- lanes: off unchanged, on only appends ----------------------------------------------------


@pytest.mark.parametrize("extra", [["--self-mirror", "0.5"],
                                   ["--scripted", "easy,firm,offby", "--scripted-lanes", "1"],
                                   ["--sight-pairs", "0:4@1,4:4@1"]])
def test_off_is_the_old_lane_and_on_only_appends_columns(extra):
    base = ["--scenes", "T1", "--lanes", "2", "--seed", "3", "--reader", "2", *extra]
    plain = _parse(base)
    del plain.critic_lane  # a namespace from before the option
    on = _parse(base + ["--critic-lane"])
    d = tp.policy_obs_dim(2, 0)
    assert cl.learner_obs_dim(plain) == d and cl.learner_obs_dim(on) == d + cl.PRIV_DIM
    trips = 0
    for lane in (0, 1):
        ref, new = _stream(plain, lane, 400), _stream(on, lane, 400)
        assert np.array_equal(ref[0][0], new[0][0][:, :d])
        assert new[0][0].shape[1] == d + cl.PRIV_DIM
        for (x, _), (y, priv) in zip(ref[1:], new[1:], strict=True):
            assert np.array_equal(x[0], y[0][:, :d])  # obs (of the next trip after an end)
            assert np.array_equal(y[0][:, d:], priv)  # what the lane says now
            assert x[1:5] == y[1:5]  # reward, ends, trip record
            assert np.array_equal(x[6], y[6])  # guess targets
            if x[5] is not None:
                trips += 1
                assert np.array_equal(x[5], y[5][:, :d])
    assert trips >= 1


def test_the_terminal_row_carries_the_ended_trips_numbers():
    """The final observation of a trip has the ended trip's lane numbers, the next reset row
    the new trip's (self-mirror flips are drawn per trip)."""
    a = _parse(["--scenes", "T1", "--lanes", "1", "--seed", "5", "--self-mirror", "0.5",
                "--critic-lane"])
    ln = tp.Lane(a, 0, None)
    rng = np.random.default_rng(0)
    ln.reset()
    seen = set()
    for _ in range(3000):
        before = cl.privileged(ln)
        o, _, term, trunc, ep, final, _ = ln.step(rng.uniform(-1, 1, (2, 3)).astype(np.float32))
        if ep is not None:
            assert np.array_equal(final[:, -cl.PRIV_DIM:], before)
            assert np.array_equal(o[:, -cl.PRIV_DIM:], cl.privileged(ln))
            seen.add(("~m" in ep["kind"], int(before[0, 1])))
        if len(seen) == 2:
            break
    assert seen == {(False, 0), (True, 1)}


# --- the policy and its export ----------------------------------------------------------------


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    """A short --critic-lane run with a Reader, a guess head, scripted and self-mirror lanes."""
    out = tmp_path_factory.mktemp("cl") / "run"
    subprocess.run([sys.executable, str(TRAIN), "--output-dir", str(out), "--lanes", "3",
                    "--scripted", "easy,firm", "--scripted-lanes", "1", "--self-mirror", "0.5",
                    "--scenes", "T1", "--n-steps", "64", "--batch-size", "96", "--epochs", "1",
                    "--eval-n", "1", "--robot-steps", "640", "--log-every", "320",
                    "--checkpoint-every", "320", "--seed", "1", "--torch-threads", "1",
                    "--workers", "1", "--reader", "2", "--guess-coef", "0.5", "--critic-lane"],
                   check=True, capture_output=True)
    return out


def _load(path):
    from stable_baselines3 import PPO

    return PPO.load(str(path), device="cpu")


def test_saved_files_are_plain_and_act_like_the_training_actor(run):
    from who_leads.envs.tidycarry.critic import CriticLaneGuessPolicy
    from who_leads.envs.tidycarry.guess import GuessPolicy

    d = tp.policy_obs_dim(2, 0)
    assert json.loads((run / "cmd.txt").read_text().split("\n", 1)[1])["critic_lane"] is True
    for name, vn in (("checkpoints/model_640_steps.zip", "checkpoints/vecnormalize_640_steps.pkl"),
                     ("model.zip", "vecnormalize.pkl")):
        plain, full = _load(run / name), _load(run / "critic_lane" / Path(name).name)
        assert type(plain.policy) is GuessPolicy and plain.observation_space.shape == (d,)
        assert type(full.policy) is CriticLaneGuessPolicy
        assert full.observation_space.shape == (d + cl.PRIV_DIM,)
        with open(run / vn, "rb") as f:
            norm = pickle.load(f)
        with open(run / "critic_lane" / Path(vn).name, "rb") as f:
            fnorm = pickle.load(f)
        assert norm.obs_rms.mean.shape == (d,) and norm.observation_space.shape == (d,)
        assert np.array_equal(norm.obs_rms.mean, fnorm.obs_rms.mean[:d])
        assert np.array_equal(norm.obs_rms.var, fnorm.obs_rms.var[:d])
        rng = np.random.default_rng(0)
        x = th.as_tensor(rng.normal(size=(64, d + cl.PRIV_DIM)), dtype=th.float32)
        y = x.clone()
        y[:, d:] = th.as_tensor(rng.normal(size=(64, cl.PRIV_DIM)), dtype=th.float32)
        with th.no_grad():
            a_full = full.policy.get_distribution(x).distribution.mean
            a_other = full.policy.get_distribution(y).distribution.mean
            a_plain = plain.policy.get_distribution(x[:, :d]).distribution.mean
            assert th.equal(a_full, a_other) and th.equal(a_full, a_plain)  # actor: prefix only
            assert th.equal(full.policy.guess(x), plain.policy.guess(x[:, :d]))
            assert th.equal(full.policy.log_std, plain.policy.log_std)
            v_full, v_other = full.policy.predict_values(x), full.policy.predict_values(y)
            assert not th.allclose(v_full, v_other)  # the critic reads the extra columns
            zero = x.clone()
            zero[:, d:] = 0
            assert th.allclose(full.policy.predict_values(zero),
                               plain.policy.predict_values(x[:, :d]), atol=1e-6)


def test_plain_files_load_as_a_pool_partner_and_train_with_it(run, tmp_path):
    from lanes import FrozenPartner, load_partner

    model, norm, reader = load_partner(str(run / "model.zip"))
    fp = FrozenPartner(model, norm)
    assert fp.direct and reader is not None  # the exact fast path of a plain GuessPolicy
    out = tmp_path / "pool"
    subprocess.run([sys.executable, str(TRAIN), "--output-dir", str(out), "--lanes", "2",
                    "--pool", f"cl={run / 'model.zip'}", "--pool-lanes", "1", "--pool-mirror",
                    "0.5", "--scenes", "T1", "--n-steps", "64", "--batch-size", "96",
                    "--epochs", "1", "--eval-n", "1", "--robot-steps", "192", "--log-every", "96",
                    "--seed", "2", "--torch-threads", "1", "--workers", "1", "--critic-lane",
                    "--allow-heldout"], check=True, capture_output=True)
    assert _load(out / "model.zip").observation_space.shape == (tp.policy_obs_dim(0, 0),)


def test_warm_start_into_critic_lane_keeps_the_actor(run, tmp_path):
    """--init-from a plain file with --critic-lane and learning rate 0: the exported model is the
    source, weight for weight (the critic's privileged columns start at zero), and the normalizer
    of the actor's inputs is the source's."""
    out = tmp_path / "warm"
    src = run / "model.zip"
    subprocess.run([sys.executable, str(TRAIN), "--output-dir", str(out), "--lanes", "2",
                    "--scripted", "easy", "--scripted-lanes", "1", "--scenes", "T1",
                    "--n-steps", "64", "--batch-size", "96", "--epochs", "1", "--eval-n", "1",
                    "--robot-steps", "192", "--log-every", "96", "--seed", "3",
                    "--torch-threads", "1", "--workers", "1", "--reader", "2", "--guess-coef",
                    "0.5", "--guess-clone", "0", "--lr", "0", "--no-norm-reward",
                    "--init-from", str(src), "--critic-lane"], check=True, capture_output=True)
    a, b = _load(src).policy.state_dict(), _load(out / "model.zip").policy.state_dict()
    assert a.keys() == b.keys() and all(th.equal(a[k], b[k]) for k in a)
    full = _load(out / "critic_lane" / "model.zip").policy.state_dict()
    w = full["mlp_extractor.value_net.0.weight"]
    assert th.equal(w[:, :a["mlp_extractor.value_net.0.weight"].shape[1]],
                    a["mlp_extractor.value_net.0.weight"])
    assert not w[:, -cl.PRIV_DIM:].any()


def test_warm_start_of_a_plain_run_is_unchanged(run, tmp_path):
    """Without --critic-lane the warm start still loads the exported file exactly."""
    out = tmp_path / "plainwarm"
    src = run / "model.zip"
    subprocess.run([sys.executable, str(TRAIN), "--output-dir", str(out), "--lanes", "1",
                    "--scenes", "T1", "--n-steps", "64", "--batch-size", "64", "--epochs", "1",
                    "--eval-n", "1", "--robot-steps", "128", "--log-every", "64", "--seed", "3",
                    "--torch-threads", "1", "--workers", "1", "--reader", "2", "--guess-coef",
                    "0.5", "--guess-clone", "0", "--lr", "0", "--init-from", str(src)],
                   check=True, capture_output=True)
    a, b = _load(src).policy.state_dict(), _load(out / "model.zip").policy.state_dict()
    assert all(th.equal(a[k], b[k]) for k in a)
    assert not (out / "critic_lane").exists()


def test_ev_by_lane_kind():
    a = _parse(["--lanes", "3", "--scripted", "easy", "--scripted-lanes", "1"])
    # seats: lane 0 scripted (1 seat), lanes 1 and 2 self (2 seats each)
    rng = np.random.default_rng(0)
    ret = rng.normal(size=(50, 5))
    val = ret.copy()
    val[:, 0] = 0.0  # the scripted seat: no fit
    ev = cl.ev_by_lane_kind(a, val, ret)
    assert ev["self"] == pytest.approx(1.0) and ev["scripted"] == pytest.approx(0.0, abs=1e-12)
    assert "pool" not in ev


def test_runs_log_ev_per_lane_kind(run):
    import csv

    rows = list(csv.DictReader(open(run / "progress.csv")))
    assert any(r.get("critic/ev_self") for r in rows)
    assert any(r.get("critic/ev_scripted") for r in rows)


def test_refused_with_reader_norm_init():
    with pytest.raises(SystemExit, match="critic-lane"):
        tp.check_partner_args(_parse(["--critic-lane", "--reader-norm-init", "100"]))


def test_default_is_off():
    assert _parse([]).critic_lane is False
