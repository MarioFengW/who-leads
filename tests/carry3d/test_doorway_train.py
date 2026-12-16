import copy
import json
import os
import subprocess
import sys
from collections import deque
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

from cocarry import doorway_train as train
from cocarry.doorway import DOORWAY_X, HiddenGoalDoorway, motor_stiffness_from_action


@pytest.fixture(scope="module", autouse=True)
def single_torch_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(previous)


def _config(**options):
    return replace(
        train.DoorwayTrainConfig(
            seed=8543,
            num_envs=2,
            workers=1,
            total_steps=2048,
            rollout_decisions=32,
            bptt_chunk=8,
            minibatch_size=64,
            epochs=2,
            max_decision_steps=11,
        ),
        **options,
    )


@pytest.mark.parametrize("arm", ["plain", "memory"])
def test_smoke_train_and_export_independent_actor(tmp_path, arm):
    config = _config(arm=arm)
    result = train.train_doorway(config, tmp_path)
    metrics = result.metrics
    assert metrics["decisions"] == config.total_steps // 2
    assert metrics["steps"] <= 2 * metrics["decisions"]
    for name in ("policy_loss", "value_loss", "gradient_norm", "entropy"):
        assert np.isfinite(metrics[name])
    assert metrics["gradient_norm"] > 0
    assert metrics["max_abs_executed_action"] <= 1
    assert np.all(
        (-2 <= np.asarray(metrics["log_std"]))
        & (np.asarray(metrics["log_std"]) <= -0.5)
    )
    assert metrics["ppo_ratio_max_error"] < 1e-5
    if arm == "memory":
        assert metrics["first_minibatch_mid_chunk_resets"] > 0
    assert metrics["outcomes"]["timeout"] > 0
    assert int((tmp_path / "pid").read_text()) == os.getpid()
    assert json.loads((tmp_path / "metrics.json").read_text()) == metrics
    payload = torch.load(result.actor_path, weights_only=True)
    assert set(payload) == {"arm", "config", "actor"}
    assert all("critic" not in name for name in payload["actor"])
    actor = train.load_doorway_actor(result.actor_path)
    obs = HiddenGoalDoorway().reset(902)[0]
    for _ in range(5):
        assert np.max(np.abs(actor.act(obs, deterministic=False))) <= 1


def test_recurrent_log_prob_replay_keeps_mid_chunk_episode_resets():
    config = _config(num_envs=1, bptt_chunk=8, minibatch_size=16, max_decision_steps=3)
    with train.DoorwayWorkers(config) as workers:
        trainer = train._Trainer(config, workers)
        trainer.start()
        rollout = trainer.collect(16)
        assert rollout.data.done[2, 0] and rollout.data.done[5, 0]
        assert rollout.h0[1].abs().max() > 0
        assert torch.count_nonzero(rollout.data.previous[3, 0]) == 0
        assert torch.count_nonzero(rollout.data.previous[4, 0]) > 0
        for times, lanes in train._minibatches(
            rollout, config, torch.Generator().manual_seed(123)
        ):
            replayed = train._replay_log_prob(
                trainer.actor, rollout, times, lanes, config.bptt_chunk
            )
            torch.testing.assert_close(
                replayed, rollout.data.log_prob[times, lanes], rtol=0, atol=1e-6
            )
        tampered = replace(
            rollout, data=replace(rollout.data, log_prob=rollout.data.log_prob + 0.02)
        )
        with pytest.raises(RuntimeError, match="PPO first minibatch ratio"):
            trainer.update(tampered)
        metrics = trainer.update(rollout)
        assert metrics["first_minibatch_mid_chunk_resets"] >= 2
        assert metrics["ppo_ratio_max_error"] < 1e-5


def test_train_both_ends_replays_partner_lanes_and_keeps_step_count():
    config = _config(
        num_envs=2, bptt_chunk=8, minibatch_size=16, max_decision_steps=5,
        clean_self_play=True, train_both_ends=True,
    )
    with train.DoorwayWorkers(config) as workers:
        trainer = train._Trainer(config, workers)
        trainer.start()
        rollout = trainer.collect(16)
        data = rollout.data
        assert data.log_prob.shape == (16, 4)
        assert rollout.h0.shape[1] == 4 and rollout.next_value.shape == (4,)
        # Partner lanes share team reward/done and are a different Mover's actions.
        torch.testing.assert_close(data.reward[:, :2], data.reward[:, 2:])
        assert torch.equal(data.done[:, :2], data.done[:, 2:])
        assert not torch.equal(data.raw_action[:, :2], data.raw_action[:, 2:])
        batches = list(
            train._minibatches(rollout, config, torch.Generator().manual_seed(1))
        )
        single = replace(config, train_both_ends=False)
        half = replace(
            rollout,
            data=train._Decision(
                **{
                    name: getattr(data, name)[:, :2]
                    for name in train._Decision.__dataclass_fields__
                }
            ),
            h0=rollout.h0[:, :2],
            next_value=rollout.next_value[:2],
        )
        assert len(batches) == len(
            list(train._minibatches(half, single, torch.Generator().manual_seed(1)))
        )
        for times, lanes in batches:
            replayed = train._replay_log_prob(
                trainer.actor, rollout, times, lanes, config.bptt_chunk
            )
            torch.testing.assert_close(
                replayed, data.log_prob[times, lanes], rtol=0, atol=1e-6
            )
        assert trainer.update(rollout)["ppo_ratio_max_error"] < 1e-5
    with pytest.raises(ValueError, match="clean_self_play"):
        _config(train_both_ends=True)


def test_partner_transforms_change_physics_and_keep_learner_log_prob():
    config = _config(num_envs=1, max_decision_steps=50)
    base = train.PartnerTransform("current", 1.0, 0)
    with train.DoorwayWorkers(config) as workers:
        trainer = train._Trainer(config, workers)
        trainer.start()
        checkpoint = copy.deepcopy(trainer.checkpoint({}, 0))
        variants = (
            base,
            replace(base, effort=0.4),
            replace(base, delay=4),
            replace(base, kind="mirror"),
            replace(base, kind="snapshot", snapshot=1),
        )
        trajectories, first_actions = [], []
        for transform in variants:
            trainer.restore(copy.deepcopy(checkpoint))
            learner_end = trainer.lanes[0].learner_end
            if transform.snapshot is not None:
                frozen = copy.deepcopy(trainer.actor).requires_grad_(False)
                frozen.action_head.bias.add_(0.3)
                trainer.snapshots[transform.snapshot] = frozen
            fifo = deque(np.zeros((transform.delay, 3), dtype=np.float32))
            trainer.lanes[0] = train._PartnerLane(learner_end, transform, fifo)
            rollout = trainer.collect(8)
            first_actions.append(rollout.data.raw_action[0].clone())
            command = trainer.scenes[0].commands[learner_end]
            np.testing.assert_array_equal(
                command, rollout.data.raw_action[-1, 0].clip(-1, 1)
            )
            assert torch.count_nonzero(rollout.data.obs[..., 7:14]) == 0
            for times, lanes in train._minibatches(
                rollout, config, torch.Generator().manual_seed(5)
            ):
                replayed = train._replay_log_prob(
                    trainer.actor, rollout, times, lanes, config.bptt_chunk
                )
                torch.testing.assert_close(
                    replayed, rollout.data.log_prob[times, lanes], rtol=0, atol=1e-6
                )
            trajectories.append(trainer.scenes[0].obs[:, -1, 36:48].copy())
        for first_action in first_actions[1:]:
            assert torch.equal(first_action, first_actions[0])
        for trajectory in trajectories[1:]:
            assert np.abs(trajectory - trajectories[0]).max() > 1e-5


def test_critic_learner_order_and_timeout_bootstrap(monkeypatch):
    config = _config(num_envs=1, max_decision_steps=1)
    with train.DoorwayWorkers(config) as workers:
        trainer = train._Trainer(config, workers)
        trainer.start()
        scene = trainer.scenes[0]
        partner = train.PartnerTransform("mirror", 0.7, 3)
        scene = replace(scene, commands=np.arange(6, dtype=np.float32).reshape(2, 3))
        inp = train.critic_observation(scene, 1, partner)
        assert inp.shape == (train.CRITIC_OBS_DIM,) == (260,)
        np.testing.assert_array_equal(inp[:240], scene.raw[::-1].ravel())
        np.testing.assert_array_equal(inp[240:242], scene.raw[1, 32:34])
        assert inp[242:248].sum() == 1
        np.testing.assert_allclose(inp[248:251], [scene.width, 0.7, 0.75])
        np.testing.assert_array_equal(inp[251:254], [0, 1, 0])
        np.testing.assert_array_equal(inp[-6:], scene.commands[::-1].ravel())

        actual_step = workers.step
        captured = []

        def step(actions, width):
            transitions = actual_step(actions, width)
            captured.extend(transitions)
            return transitions

        monkeypatch.setattr(workers, "step", step)
        lane = trainer.lanes[0]
        rollout = trainer.collect(1)
        assert captured[0].outcome == "timeout"
        final = captured[0].timeout_scene
        assert not hasattr(final, "time_fraction")
        assert np.count_nonzero(final.commands) and not np.count_nonzero(
            trainer.scenes[0].commands
        )
        critic_input = train.critic_observation(final, lane.learner_end, lane.transform)
        with torch.no_grad():
            expected = config.gamma * trainer.critic(
                torch.from_numpy(critic_input[None])
            )
        torch.testing.assert_close(rollout.data.timeout_bootstrap[0], expected)
        torch.testing.assert_close(
            train._advantages(rollout, config)[0],
            rollout.data.reward[0] + expected - rollout.data.value[0],
        )


@pytest.mark.parametrize("arm", ["plain", "memory", "memory_stiffness"])
def test_deployment_checkpoint_repeats_two_episodes_bit_exact(tmp_path, arm):
    core = train.ActorCore(arm)
    actor = train.DoorwayActor(core)
    path = train.export_doorway_actor(tmp_path / "actor.pt", core, _config(arm=arm))
    loaded = train.load_doorway_actor(path)
    env = HiddenGoalDoorway()
    prior_episode = []
    for _ in range(2):
        actor.reset(125)
        loaded.reset(125)
        obs = env.reset(775, goal_y=0.9, info_mode="informed_minus")
        this_episode = []
        for _ in range(50):
            action = actor.act(obs[0])
            np.testing.assert_array_equal(action, loaded.act(obs[0]))
            this_episode.append(action.tobytes())
            obs, outcome, _ = env.step([action, action])
            assert outcome is None
        if prior_episode:
            assert this_episode == prior_episode
        prior_episode = this_episode


@pytest.mark.parametrize("arm", ["memory", "memory_stiffness"])
def test_atomic_resume_survives_interrupted_save_and_replays_exactly(
    tmp_path, monkeypatch, arm
):
    config = _config(
        arm=arm,
        total_steps=64,
        rollout_decisions=8,
        bptt_chunk=4,
        checkpoint_interval=32,
        snapshot_interval=16,
        snapshot_warmup=0,
        snapshot_capacity=2,
        max_decision_steps=7,
        epochs=1,
    )
    output = tmp_path / "interrupted"
    save = torch.save

    def interrupted_save(payload, stream, *args, **kwargs):
        if Path(stream.name).name == "resume.pt.tmp" and payload["steps"] >= 64:
            stream.write(b"partial file")
            raise OSError("simulated interrupted save")
        return save(payload, stream, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(torch, "save", interrupted_save)
        with pytest.raises(OSError, match="simulated interrupted save"):
            train.train_doorway(config, output)
    previous = torch.load(output / "resume.pt", weights_only=False)
    assert previous["steps"] == 32
    assert (output / "resume.pt.tmp").read_bytes() == b"partial file"
    assert previous["ring"] == [32]
    journal = output / "metrics.jsonl"
    with journal.open("a") as stream:
        stream.write('{"updates": 2, "uncommitted": true}\n')
    for changed in (
        replace(config, arm="plain"),
        replace(config, seed=config.seed + 1),
    ):
        with pytest.raises(ValueError, match="configuration mismatch"):
            train.train_doorway(changed, output)

    resumed = train.train_doorway(config, output)
    uninterrupted = train.train_doorway(config, tmp_path / "reference")
    assert resumed.metrics["steps"] == uninterrupted.metrics["steps"] == 64
    assert resumed.metrics["updates"] == 2
    assert resumed.metrics["ppo_ratio_max_error"] == 0.0
    resumed_data = torch.load(resumed.resume_path, weights_only=False)
    uninterrupted_data = torch.load(uninterrupted.resume_path, weights_only=False)
    for group in ("actor", "critic"):
        for name, expected in uninterrupted_data[group].items():
            assert torch.equal(resumed_data[group][name], expected)
    assert resumed_data["ring"] == uninterrupted_data["ring"] == [32, 64]
    assert resumed_data["outcomes"] == uninterrupted_data["outcomes"]
    assert resumed_data["passed_episodes"] == uninterrupted_data["passed_episodes"]
    assert not (output / "resume.pt.tmp").exists()
    records = [json.loads(line) for line in journal.read_text().splitlines()]
    assert [record["updates"] for record in records] == [1, 2]
    assert "uncommitted" not in records[1]
    if arm == "memory_stiffness":
        assert (
            resumed_data["critic"]["net.0.weight"].shape[1] == train.CRITIC_OBS_DIM + 2
        )
        assert train.load_doorway_actor(resumed.actor_path).core.action_size == 4


def test_stiffness_arm_initialization_and_partner_transforms():
    core = train.ActorCore("memory_stiffness")
    assert core.action_size == 4 and core.hidden_size == 128
    assert core.log_std.shape == (4,)
    assert torch.count_nonzero(core.action_head.bias[:3]) == 0
    assert core.action_head.bias[3].item() == pytest.approx(np.arctanh(0.9))
    assert motor_stiffness_from_action(
        core.action_head.bias[3].tanh().item()
    ) == pytest.approx(0.9575)
    weights = core.action_head.weight[:3]
    torch.testing.assert_close(weights @ weights.T, torch.eye(3) * 0.01**2)
    previous = deque([np.array([0, 0, 0, 1], dtype=np.float32)])
    transform = train.PartnerTransform("mirror", 0.75, 1)
    np.testing.assert_array_equal(
        transform.apply(np.array([0.4, 0.8, 0.4, -0.6]), previous), [0, 0, 0, 1]
    )
    np.testing.assert_allclose(
        transform.apply(np.zeros(4), previous), [0.3, -0.6, -0.3, -0.6]
    )


def test_potential_and_reward_keep_hovering_unprofitable():
    goal = (3.5, 0.9)
    for y in (-0.36, 0.0, 0.36):
        for width in (0.9, 1.5):
            before = train.doorway_distance((DOORWAY_X - 1e-8, y), goal, width)
            at = train.doorway_distance((DOORWAY_X, y), goal, width)
            assert before == pytest.approx(at, abs=1e-7)
    for x in np.linspace(-0.45, 4.45, 15):
        for y in np.linspace(-2.35, 2.35, 17):
            assert train.doorway_potential((x, y), goal, 0.9) >= 0
    near = train.doorway_potential((3.4, 0.75), goal, 0.9)
    farther = train.doorway_potential((3.23, 0.78), goal, 0.9)
    assert near > farther > 0
    assert train.doorway_distance((0, 1.8), goal, 0.9) > np.linalg.norm(
        np.subtract((0, 1.8), goal)
    )
    load = np.zeros(2)
    commands = np.zeros((2, 3))

    def reward(potential, next_potential, outcome=None):
        return train.doorway_reward(
            potential, next_potential, outcome, load, load, commands, commands
        )

    assert reward(near, near) == -0.005
    assert reward(farther, near) + reward(near, farther) == pytest.approx(-0.01)
    for failure in ("collision", "drop", "detach"):
        assert reward(near, 2.0, failure) == pytest.approx(-2 * near - 5.005)
    assert reward(near, 2.0, "success") == pytest.approx(14.995)
    assert reward(near, 2.0, "timeout") == pytest.approx(2 * (2.0 - near) - 0.005)
    loaded = train.doorway_reward(
        near, near, None, np.full(2, 35), np.full(2, 2), np.full((2, 3), 0.5), commands
    )
    assert loaded == pytest.approx(-0.005 - 0.10 * 4 * 0.65**2 - 0.001 * 6 * 0.5**2)


def test_training_defaults_and_small_orthogonal_action_head():
    config = train.DoorwayTrainConfig()
    assert (config.rollout_decisions, config.minibatch_size, config.entropy_coef) == (
        64,
        512,
        0.002,
    )
    assert (
        config.max_decision_steps,
        config.snapshot_capacity,
        config.snapshot_warmup,
    ) == (450, 4, 800_000)
    assert train._MAX_DELAY == 4
    for arm in ("plain", "memory"):
        head = train.ActorCore(arm).action_head
        assert torch.count_nonzero(head.bias) == 0
        torch.testing.assert_close(head.weight @ head.weight.T, torch.eye(3) * 0.01**2)


def test_snapshot_warmup_and_half_of_current_self_play_is_clean():
    config = _config(num_envs=1)
    trainer = train._Trainer(config, train.DoorwayWorkers(config))
    assert trainer.next_snapshot == 800_000
    trainer.steps = 799_999
    trainer._refresh_snapshots()
    assert not trainer.ring
    trainer.steps = 800_000
    trainer._refresh_snapshots()
    assert list(trainer.ring) == [800_000]
    assert trainer.next_snapshot == 1_050_000
    draws = [trainer._draw_partner(0).transform for _ in range(2000)]
    current = [draw for draw in draws if draw.kind == "current"]
    clean = [draw for draw in current if draw.effort == 1 and draw.delay == 0]
    assert 0.45 < len(clean) / len(current) < 0.55
    assert all(0.65 <= draw.effort <= 1 and 0 <= draw.delay <= 4 for draw in draws)
    assert any(draw.snapshot == 800_000 for draw in draws)


def test_training_uses_full_rollouts_and_appends_windowed_metrics(tmp_path):
    config = _config(
        total_steps=65, rollout_decisions=8, max_decision_steps=3, epochs=1
    )
    result = train.train_doorway(config, tmp_path)
    records = [
        json.loads(line)
        for line in (tmp_path / "metrics.jsonl").read_text().splitlines()
    ]
    assert [row["decisions"] for row in records] == [16, 32, 48]
    assert all(row["rollout_decisions"] == 8 for row in records)
    assert sum(row["episodes"] for row in records) == sum(
        result.metrics["outcomes"].values()
    )
    for row in records:
        assert np.isfinite(row["mean_return"]) and np.isfinite(row["mean_max_bar_x"])
        assert row["timeout_rate"] == 1 and row["drop_rate"] == row["detach_rate"] == 0


def _cli(script, *args):
    root = Path(__file__).resolve().parents[2]
    completed = subprocess.run(
        [sys.executable, str(root / "scripts/carry3d" / script), *args],
        cwd=root,
        env={**os.environ, "OMP_NUM_THREADS": "1"},
        capture_output=True,
        text=True,
        check=True,
        timeout=45,
    )
    return json.loads(completed.stdout)


def test_throughput_cli_smoke():
    stats = _cli(
        "bench_throughput.py", "--workers", "1", "2", "--lanes", "2", "--decisions", "3"
    )
    assert [run["workers"] for run in stats["runs"]] == [1, 2]
    for run in stats["runs"]:
        assert (run["decisions"], run["steps"]) == (6, 12)
        assert run["steps_per_second"] == pytest.approx(2 * run["decisions_per_second"])


def test_training_cli_fresh_ignores_previous_configuration(tmp_path):
    # A foreign checkpoint would fail the config guard on a normal resume.
    torch.save({"version": 1, "config": {"arm": "memory"}}, tmp_path / "resume.pt")
    stats = _cli(
        "train_doorway.py",
        "--arm",
        "plain",
        "--seed",
        "3",
        "--total-steps",
        "500",
        "--max-updates",
        "1",
        "--num-envs",
        "1",
        "--workers",
        "1",
        "--epochs",
        "1",
        "--output-dir",
        str(tmp_path),
        "--fresh",
    )
    assert stats["decisions"] == 64 and stats["config"]["arm"] == "plain"
    assert (tmp_path / f"actor_{stats['steps']}.pt").is_file()


def test_scripted_headroom_cli_smoke():
    stats = _cli(
        "scripted_headroom.py", "--scenes", "1", "--width", "1.0", "--seed", "43732"
    )
    assert stats["passage_x"] == 2.2
    assert stats["width"] == 1.0
    assert stats["trials"] == 4
    assert stats["drop_rate"] == stats["outcomes"].get("drop", 0) / stats["trials"]
    matches = stats["matches"]
    assert {(match["leader_index"], match["leader_end"]) for match in matches} == {
        (0, 0),
        (0, 1),
        (1, 0),
        (1, 1),
    }
    assert sum(stats["outcomes"].values()) == len(matches) == 4
    assert (
        stats["passage_rate"] == sum(match["passed_doorway"] for match in matches) / 4
    )
    assert stats["docking_rate"] == sum(match["docked"] for match in matches) / 4
    assert stats["detach_rate"] == stats["outcomes"].get("detach", 0) / 4
    assert stats["mean_match_p95_wrist_force_n"] > 0
