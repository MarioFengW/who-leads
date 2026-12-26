from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
import torch
from torch.nn import functional as F

from audit_predictor import timing_report
from demo_data import windows
from event_model import EventModel, EVENTS, load_net
from forecast import balanced_indices, calibrate, fit_timing, inputs, metrics
from refit import partitions


class ForecastTests(unittest.TestCase):
    def test_split_excludes_old_validation(self):
        ends = np.arange(1, 151) * 20
        val = list(range(15))
        train, tune = partitions(ends, val, 100)
        self.assertEqual((len(train), len(tune)), (120, 15))
        self.assertEqual(len(set(train) | set(tune) | set(val)), 150)

    def test_balancing_preserves_length_and_episode_split(self):
        y = torch.zeros(220, dtype=torch.long)
        y[1:3], y[218:] = 1, 2
        indices = torch.arange(200)
        sampled = balanced_indices(y, indices, torch.Generator().manual_seed(32))
        self.assertEqual(len(sampled), len(indices))
        self.assertTrue((sampled < 200).all())
        self.assertGreaterEqual(int((y[sampled] == 1).sum()), 100)
        with self.assertRaises(ValueError):
            balanced_indices(y, indices[5:], None)

    def test_missing_imminent_class_is_penalized(self):
        y = torch.tensor([0, 0, 1, 2])
        x = F.one_hot(torch.tensor([0, 0, 2, 2]), len(EVENTS)).float()
        stats = metrics(x, y)
        self.assertEqual(stats['recall'], .5)
        self.assertAlmostEqual(stats['event_f1'], 1/3)
        self.assertEqual(stats['confusion'][1][2], 1)

    def test_reports_unique_episodes_for_multiple_hits(self):
        logits = F.one_hot(torch.tensor([1, 1, 2, 1]), len(EVENTS)).float()
        counts = timing_report(logits, torch.tensor([1, 1, 1, 0]),
                               torch.tensor([8, 9, 10, 11]), np.array([10, 20]))
        self.assertEqual(counts['close_0_1'], dict(correct=2, positive=3, predicted=3,
                                                  episodes_hit=1, episodes_positive=2))

    def test_prior_correction_reduces_false_alarms(self):
        logits = torch.tensor([[0., .1, -2., -2., -2.], [0., 5., -2., -2., -2.]])
        _, shift, stats = calibrate(logits, torch.tensor([0, 1]), torch.tensor([99, 1, 0, 0, 0]), 0.)
        self.assertTrue(torch.isfinite(shift).all())
        self.assertEqual(stats['false_alarm'], 0)
        self.assertEqual(stats['recall'], 1)

    def test_motion_uses_backward_differences(self):
        net = EventModel(8, True, motion=True)
        net.classifier = torch.nn.Identity()
        x = torch.arange(6.).view(6, 1)
        rgb, q = inputs(x, x, torch.tensor([4]))
        self.assertEqual(net(rgb, q).tolist(), [[4., 25., 25.]])

    def test_refit_keeps_adapter_and_checkpoint_compatibility(self):
        torch.manual_seed(7)
        policy = SimpleNamespace(horizon=8, n_obs_steps=3, action_dim=8, obs_as_global_cond=True,
            n_action_steps=8, noise_scheduler=SimpleNamespace(config=SimpleNamespace(prediction_type='epsilon')),
            device='cpu', obs_feature_dim=4)
        net = EventModel(12, True, motion=True)
        net.adapter.weight.data.fill_(.4)
        expected = net.adapter.weight.clone()
        ends = np.array([32, 64, 96])
        data = SimpleNamespace(rgb=torch.zeros(96, 1), state=torch.randn(96, 8),
                               labels=torch.arange(96) % 3)
        args = SimpleNamespace(forecast_lr=.001, seed=7, device='cpu', forecast_epochs=2,
                               batch=8, max_false_alarm=.01)
        fit_timing(net, data, windows(ends, [0, 1]), windows(ends, [2]), args, lambda **row: None)
        self.assertTrue(torch.equal(net.adapter.weight, expected))
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/'net.pt'
            payload = dict(state=net.state_dict(), events=EVENTS, arm=0, checkpoint='ck', proprio=True)
            torch.save(payload, path)
            legacy, _ = load_net(path, policy, 0, 'ck')
            self.assertFalse(legacy.motion)
            torch.save(dict(payload, motion=True), path)
            restored, _ = load_net(path, policy, 0, 'ck')
            self.assertTrue(restored.motion)
            x = inputs(data.rgb, data.state, torch.tensor([7, 8]))
            self.assertTrue(torch.equal(net(*x), restored(*x)))

class MotionInputTests(unittest.TestCase):
    def test_rgb_uses_last_frame_and_signed_differences(self):
        net = EventModel(12, motion=True)
        rgb = torch.tensor([90, 100, 80], dtype=torch.uint8).view(1, 3, 1, 1, 1)
        captured = []
        hook = net.vision.register_forward_pre_hook(lambda net, args: captured.append(args[0]))
        try:
            net(rgb.expand(1, 3, 3, 64, 80), torch.zeros(1, 3, 8))
        finally:
            hook.remove()
        expected = torch.tensor([80., 160., -320.]) / 255
        torch.testing.assert_close(captured[0][0, ::3, 0, 0], expected)

class ScreenTests(unittest.TestCase):
    def test_cap_excludes_late_success_and_late_forecast(self):
        import json
        from report_screen import summarize_episode
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)
            rows = [dict(arm=0, step=i, prob=prob)
                    for i, prob in enumerate(([.9, .1], [.1, .9]))]
            (folder / "1.log").write_text("".join("EVENT " + json.dumps(row) + "\n" for row in rows))
            result = folder / "1.txt"
            result.write_text("1")
            self.assertEqual(summarize_episode(folder, 1, 1), (0, 0))
            self.assertEqual(summarize_episode(folder, 1, 2), (1, 1))
            result.write_text("0")
            with self.assertRaises(ValueError):
                summarize_episode(folder, 1, 3)
