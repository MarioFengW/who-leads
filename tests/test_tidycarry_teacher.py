"""C2 teacher with partner state, student without (teacher.py, --teacher-input, --teacher)."""

import argparse
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch as th

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "tidycarry"))
import critic_lane as cl  # noqa: E402
import teacher as teach  # noqa: E402
import train_ppo as tp  # noqa: E402

TRAIN = Path(tp.__file__)
SMALL = ["--n-steps", "64", "--batch-size", "96", "--epochs", "1", "--eval-n", "1",
         "--log-every", "320", "--torch-threads", "1", "--workers", "1"]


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


# --- partner state ---


def _raw(pose, vel):
    return {"robot_pose": np.array(pose, float), "robot_vel": np.array(vel, float)}


def test_partner_state_in_the_own_frame():
    raw = _raw(((2.0, 3.0, 0.0), (3.6, 3.0, math.pi)), ((0, 0, 0), (0.3, 0.1, 0.5)))
    rows = teach.partner_state(raw, (4.0, 0.0), (0, 1))
    assert rows.shape == (2, teach.TEACH_DIM) and rows.dtype == np.float32
    np.testing.assert_allclose(rows[0], (1.6, 0, -1, 0, 0.3, 0.1, 0.5, 0.0), atol=1e-6)
    np.testing.assert_allclose(rows[1], (1.6, 0, -1, 0, 0, 0, 0, 1.0), atol=1e-6)
    # turn the whole world by 0.7 rad: the own-frame numbers stay
    t = 0.7
    c, s = math.cos(t), math.sin(t)
    rot = np.array(((c, -s), (s, c)))
    p = np.array(((2.0, 3.0), (3.6, 3.0))) @ rot.T
    v = np.array((0.3, 0.1)) @ rot.T
    raw2 = _raw(((*p[0], t), (*p[1], math.pi + t)), ((0, 0, 0), (*v, 0.5)))
    np.testing.assert_allclose(teach.partner_state(raw2, (4.0, 0.0), (0, 1)), rows, atol=1e-6)
    assert teach.partner_state(raw, (None, math.inf), (1,))[0, -1] == 2.0  # none = 8 m


def test_a_mirrored_seat_sees_the_mirror_image():
    raw = _raw(((2.0, 3.0, 0.3), (3.5, 3.4, -2.0)), ((0.1, 0.2, 0.3), (0.2, -0.1, 0.4)))
    plain = teach.partner_state(raw, (4.0, 4.0), (0, 1))
    flip = teach.partner_state(raw, (4.0, 4.0), (0, 1), flips=(1,))
    assert np.array_equal(plain[0], flip[0])
    sign = np.array((1, -1, 1, -1, 1, -1, -1, 1), np.float32)
    np.testing.assert_allclose(flip[1], plain[1] * sign)
    # = the partner state in the world mirrored across y (yaw -> -yaw), as mirror.py does
    mraw = _raw(((2.0, -3.0, -0.3), (3.5, -3.4, 2.0)), ((0.1, -0.2, -0.3), (0.2, 0.1, -0.4)))
    np.testing.assert_allclose(teach.partner_state(mraw, (4.0, 4.0), (1,))[0], flip[1],
                               atol=1e-6)


# --- lanes ---


def _stream(a, lane, steps):
    ln = tp.Lane(a, lane, tp.lane_partners(a, lane, None))
    rng = np.random.default_rng(lane)
    seats = 1 if ln.partners else 2
    out = [(ln.reset(), teach.lane_columns(ln) if ln.teach else None)]
    for _ in range(steps):
        out.append((ln.step(rng.uniform(-1, 1, (seats, 3)).astype(np.float32)),
                    teach.lane_columns(ln) if ln.teach else None))
    return out


BASE = ["--scenes", "T1", "--lanes", "2", "--seed", "3", "--reader", "1", "--self-mirror", "0.5",
        "--scripted", "easy,firm", "--scripted-lanes", "1"]


@pytest.mark.parametrize("flag, width", [(["--teacher-input"], teach.TEACH_DIM),
                                         (["--teacher", "x.zip", "--teacher-coef", "1"],
                                          teach.TEACH_DIM + 1)])
def test_off_is_the_old_lane_and_on_only_appends(flag, width):
    plain = _parse(BASE)
    for k in ("teacher_input", "teacher", "teacher_coef", "teacher_alpha", "teacher_warmup",
              "teacher_epochs"):
        delattr(plain, k)  # a namespace from before the options
    on = _parse(BASE + flag)
    d = tp.policy_obs_dim(1, 0)
    assert cl.learner_obs_dim(plain) == d and cl.learner_obs_dim(on) == d + width
    trips = 0
    for lane in (0, 1):
        ref, new = _stream(plain, lane, 300), _stream(on, lane, 300)
        assert np.array_equal(ref[0][0], new[0][0][:, :d])
        for (x, _), (y, cols) in zip(ref[1:], new[1:], strict=True):
            assert np.array_equal(x[0], y[0][:, :d]) and np.array_equal(y[0][:, d:], cols)
            assert x[1:5] == y[1:5] and np.array_equal(x[6], y[6])
            if x[5] is not None:
                trips += 1
                assert np.array_equal(x[5], y[5][:, :d])
    assert trips


def test_lane_columns_follow_seat_flip_and_time():
    a = _parse(BASE + ["--teacher", "x.zip", "--teacher-coef", "1"])
    ln = tp.Lane(a, 1, None)  # self-play
    rng = np.random.default_rng(0)
    ln.reset()
    seen = set()
    for _ in range(3000):
        ln.step(rng.uniform(-1, 1, (2, 3)).astype(np.float32))
        cols = teach.lane_columns(ln)
        assert cols[0, -1] == cols[1, -1] == np.float32(ln.env.time)
        raw = ln.env.raw_state()
        want = teach.partner_state(raw, teach.seat_ranges(ln.env.params), (0, 1),
                                   () if ln.flip is None else (ln.flip,))
        assert np.array_equal(cols[:, :-1], want)
        seen.add(ln.flip)
        if len(seen) == 3:
            break
    assert None in seen and len(seen) >= 2
    s = tp.Lane(a, 0, tp.lane_partners(a, 0, None))  # scripted: the learner's seat only
    s.reset()
    np.testing.assert_array_equal(
        teach.lane_columns(s)[0, :-1],
        teach.partner_state(s.env.raw_state(), teach.seat_ranges(s.env.params), (s.seat,))[0])


# --- teacher and student runs ---


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    root = tmp_path_factory.mktemp("c2")
    common = ["--lanes", "3", "--scripted", "easy,firm", "--scripted-lanes", "1",
              "--self-mirror", "0.5", "--scenes", "T1", "--reader", "2", "--guess-coef", "0.5",
              "--robot-steps", "640", "--checkpoint-every", "320", *SMALL]
    t = root / "teacher"
    subprocess.run([sys.executable, str(TRAIN), "--output-dir", str(t), "--seed", "1",
                    "--teacher-input", *common], check=True, capture_output=True)
    s = root / "student"
    subprocess.run([sys.executable, str(TRAIN), "--output-dir", str(s), "--seed", "2",
                    "--teacher", str(t / "model.zip"), "--teacher-coef", "1",
                    "--teacher-warmup", "0.5", "--std-max", "1.0", *common],
                   check=True, capture_output=True)
    return t, s


def _load(path):
    from stable_baselines3 import PPO

    return PPO.load(str(path), device="cpu")


def test_teacher_reads_the_partner_state(runs):
    t, _ = runs
    d = tp.policy_obs_dim(2, 0)
    m = _load(t / "model.zip")
    assert m.observation_space.shape == (d + teach.TEACH_DIM,)
    w = m.policy.state_dict()["mlp_extractor.policy_net.0.weight"]
    assert w.shape[1] == d + teach.TEACH_DIM and w[:, d:].abs().sum() > 0
    assert json.loads((t / "eval.json").read_text())["summary"]["T1"]["trials"] == 1


def test_student_files_are_plain_and_its_actor_ignores_the_extra_columns(runs):
    from who_leads.envs.tidycarry.guess import GuessPolicy

    _, s = runs
    d = tp.policy_obs_dim(2, 0)
    plain, full = _load(s / "model.zip"), _load(s / "critic_lane" / "model.zip")
    assert type(plain.policy) is GuessPolicy and plain.observation_space.shape == (d,)
    assert full.observation_space.shape == (d + teach.TEACH_DIM + 1,)
    assert not any(k.startswith("advisor_net") for k in plain.policy.state_dict())
    assert any(k.startswith("advisor_net") for k in full.policy.state_dict())
    x = th.randn(32, d + teach.TEACH_DIM + 1)
    y = x.clone()
    y[:, d:] = th.randn(32, teach.TEACH_DIM + 1)
    with th.no_grad():
        for pol in (full.policy,):
            a1 = pol.get_distribution(x).distribution.mean
            assert th.equal(a1, pol.get_distribution(y).distribution.mean)
            assert th.equal(pol.predict_values(x), pol.predict_values(y))  # critic: prefix too
            assert th.equal(a1, plain.policy.get_distribution(x[:, :d]).distribution.mean)
            assert th.allclose(pol.predict_values(x), plain.policy.predict_values(x[:, :d]))
    rows = list(__import__("csv").DictReader(open(s / "progress.csv")))
    assert any(r.get("teacher/kl") for r in rows) and any(r.get("teacher/w") for r in rows)
    assert all(float(r["train/std_forward"]) <= 1.0 + 1e-6 for r in rows
               if r.get("train/std_forward"))


def test_student_warm_start_with_lr_0_is_the_source(runs, tmp_path):
    t, s = runs
    out = tmp_path / "warm"
    subprocess.run([sys.executable, str(TRAIN), "--output-dir", str(out), "--seed", "4",
                    "--lanes", "2", "--scripted", "easy", "--scripted-lanes", "1", "--scenes",
                    "T1", "--reader", "2", "--guess-coef", "0.5", "--guess-clone", "0",
                    "--robot-steps", "192", "--lr", "0", "--init-from", str(s / "model.zip"),
                    "--teacher", str(t / "model.zip"), "--teacher-coef", "1", "--allow-heldout",
                    *SMALL],
                   check=True, capture_output=True)
    a, b = _load(s / "model.zip").policy.state_dict(), _load(out / "model.zip").policy.state_dict()
    assert a.keys() == b.keys() and all(th.equal(a[k], b[k]) for k in a)


def test_advisor_weight():
    """w = C where the advisor matches the teacher, smaller the further it is; KL to the student."""
    import gymnasium as gym

    from who_leads.envs.tidycarry.critic import CriticLanePolicy

    a = argparse.Namespace(teacher_coef=2.0, teacher_alpha=1.0, teacher_warmup=0.0,
                           teacher_epochs=1, std_max=None, std_set="")
    pol = CriticLanePolicy(gym.spaces.Box(-np.inf, np.inf, (6,), np.float32),
                           gym.spaces.Box(-1, 1, (3,), np.float32), lambda _: 1e-3,
                           actor_dim=4, critic_dim=4, advisor=True)
    obs = th.randn(5, 6)
    with th.no_grad():
        lat = pol.mlp_extractor.forward_actor(pol.extract_features(obs, pol.pi_features_extractor))
        adv = pol.advisor_net(lat)
    holder = SimpleModel(pol)
    cls = teach.with_advisor(object, a, (None, None), None, 4)
    std = th.full((5, 3), 0.5)
    out = cls._teacher_loss(holder, obs, adv.clone(), std)
    assert th.allclose(out["w"], th.full((5,), 2.0))
    far = cls._teacher_loss(holder, obs, adv + 1.0, std)
    assert th.allclose(far["w"], 2.0 * th.exp(th.tensor(-3 * 1.0 / (2 * 0.25))))
    assert (out["kl"] >= 0).all()


def test_the_phase_moves_the_student_toward_the_teacher():
    """A few phase steps with a real learning rate lower KL(teacher || student) on the rows, and
    leave the critic untouched (the phase reaches only the actor, std and advisor)."""
    import gymnasium as gym

    from who_leads.envs.tidycarry.critic import CriticLanePolicy

    th.manual_seed(0)
    a = argparse.Namespace(teacher_coef=1.0, teacher_alpha=0.0, teacher_warmup=0.0,
                           teacher_epochs=1, std_max=None, std_set="")
    pol = CriticLanePolicy(gym.spaces.Box(-np.inf, np.inf, (6,), np.float32),
                           gym.spaces.Box(-1, 1, (3,), np.float32), lambda _: 1e-2,
                           actor_dim=4, critic_dim=4, advisor=True)
    holder = SimpleModel(pol)
    cls = teach.with_advisor(object, a, (None, None), None, 4)
    obs = th.randn(64, 6)
    t_mean, t_std = th.full((64, 3), 0.5), th.full((64, 3), 0.3)
    critic = {k: v.clone() for k, v in pol.state_dict().items() if "value" in k}
    before = float(cls._teacher_loss(holder, obs, t_mean, t_std)["kl"].mean())
    for _ in range(30):
        out = cls._teacher_loss(holder, obs, t_mean, t_std)
        pol.optimizer.zero_grad()
        out["loss"].backward()
        pol.optimizer.step()
    after = float(cls._teacher_loss(holder, obs, t_mean, t_std)["kl"].mean())
    assert after < 0.75 * before
    assert all(th.equal(v, pol.state_dict()[k]) for k, v in critic.items())


def test_warmup_must_stay_below_the_clip():
    with pytest.raises(SystemExit, match="warmup"):
        teach.check(_parse(["--teacher", "x.zip", "--teacher-coef", "1",
                            "--teacher-warmup", "9"]))


class SimpleModel:
    def __init__(self, pol):
        self.policy = pol


def test_refusals(runs, tmp_path):
    t, s = runs
    for bad in (["--teacher-input", "--teacher", "x.zip", "--teacher-coef", "1"],
                ["--teacher", "x.zip"],
                ["--teacher-input", "--critic-lane"],
                ["--teacher-input", "--reader-norm-init", "10"],
                ["--teacher", "x.zip", "--teacher-coef", "-1"],
                ["--teacher", "x.zip", "--teacher-coef", "1", "--teacher-epochs", "0"]):
        with pytest.raises(SystemExit, match="teacher"):
            tp.check_partner_args(_parse(bad))
    with pytest.raises(SystemExit, match="never a partner"):
        tp.check_partner_args(_parse(["--pool", f"t={t / 'model.zip'}", "--pool-lanes", "1"]))
    with pytest.raises(SystemExit, match="not a --teacher-input run"):
        teach.load_teacher(_parse(["--teacher", str(s / "model.zip"), "--teacher-coef", "1",
                                   "--reader", "2"]))
    with pytest.raises(SystemExit, match="Reader layout"):
        teach.load_teacher(_parse(["--teacher", str(t / "model.zip"), "--teacher-coef", "1",
                                   "--reader", "1"]))


def test_defaults_off():
    a = _parse([])
    assert not a.teacher_input and a.teacher == "" and teach.stage(a) is None
    assert teach.extra_dim(a) == 0


def test_gate_reads_easy_trips(tmp_path):
    rows = [{"robot_steps": 1, "by_kind": {"T1@s:easy": [10, 2], "T1": [5, 5]}},
            {"robot_steps": 2, "by_kind": {"T1@s:firm": [4, 4]}},
            {"robot_steps": 3, "by_kind": {"T1@s:easy": [10, 8], "T1e@s:easy": [10, 6]}}]
    g = teach.gate(rows, last=1)
    assert g["rate"] == pytest.approx(0.7) and g["rows"] == [3]
    assert teach.gate(rows, last=3)["trips"] == 30
    run = tmp_path / "r"
    run.mkdir()
    (run / "outcomes.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    out = subprocess.run([sys.executable, str(TRAIN.with_name("teacher_gate.py")), str(run),
                          "--last", "1"], check=True, capture_output=True, text=True)
    doc = json.loads(out.stdout)
    assert doc["pass"] is True and doc["teacher"]["run"] == str(run)
    out = subprocess.run([sys.executable, str(TRAIN.with_name("teacher_gate.py")), str(run),
                          "--last", "1", "--control", str(run)], check=True, capture_output=True,
                         text=True)
    assert json.loads(out.stdout)["pass"] is False  # not 0.2 above itself
