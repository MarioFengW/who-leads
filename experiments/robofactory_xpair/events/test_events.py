import unittest
from types import SimpleNamespace
from unittest.mock import Mock
import numpy as np
import torch
from torch.nn import functional as F

from demo_data import event_labels, windows, Demos
from event_model import EVENTS, EventModel, generate, medoid, denoise_loss
from evaluate import planned_event, plan_for_agent_zero


class ToyPolicy:
    horizon = 8
    noise_scheduler = SimpleNamespace(add_noise=lambda x, noise, t: x+noise)

    def conditional_sample(self, data, mask, global_cond, generator):
        noise = torch.randn(data.shape, generator=generator)
        return noise + global_cond[:, None, :]

    kwargs = {}
    model = staticmethod(lambda x, t, global_cond: x + global_cond[:, None])


class Tests(unittest.TestCase):
    def test_command_onset_bins_and_no_duplicate_ramp(self):
        a = np.zeros((26, 8))
        a[:8, -1] = 1
        a[8:11, -1] = [.9, .6, -.5]
        a[11:18, -1] = -1
        a[18:, -1] = 1
        y = event_labels(a)
        self.assertEqual(y.tolist(), [0]*3 + [2]*4 + [1]*2 + [0]*4 + [4]*4 + [3]*2 + [0]*7)

    def test_arrival_uses_last_pose_before_ramp(self):
        a = np.zeros((20, 8))
        a[:12, -1] = 1
        a[12:, -1] = -1
        a[:7, 0] = .5
        # q[7] first reaches the site, known at decision 8.
        self.assertEqual(event_labels(a, "arrival")[6:14].tolist(), [2, 1, 1, 1, 1, 1, 1, 0])
        self.assertEqual(event_labels(a)[6], 0)

    def test_no_cross_episode_windows_and_no_current_target(self):
        ends = np.array([12, 25])
        t = windows(ends, [1])
        self.assertEqual(t.tolist(), [15, 16, 17, 18, 19])
        data = Demos.__new__(Demos)
        a = torch.arange(25)
        data.features = a[:, None]
        data.rgb = a
        data.state = a-1
        data.labels = a
        data.actions = a
        ctx, rgb, state, y, commands = data.batch(t, "cpu")
        self.assertTrue(torch.equal(y, t))
        self.assertTrue(torch.equal(state[:, -1], t-1))
        self.assertTrue(torch.equal(commands[:, 2], t))
        self.assertTrue(torch.equal(rgb, ctx))
        self.assertEqual(int(commands.max()), 24)

    def test_zero_adapter_noop_matched_noise_and_no_rng_drift(self):
        net = EventModel(8, True)
        base, ctx = ToyPolicy(), torch.randn(3, 8)
        p = torch.rand(3, len(EVENTS)).softmax(1)
        rng = torch.get_rng_state()
        original, _ = generate(base, net, ctx, p, "base", 5)
        for mode in ("prior", "map", "soft", "multi"):
            out, _ = generate(base, net, ctx, p, mode, 5)
            self.assertTrue(torch.equal(out, original))
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        with self.assertRaises(ValueError):
            generate(base, net, ctx, p, "oracle", 5)

    def test_adapter_gradient_and_counterfactual_change(self):
        base, net = ToyPolicy(), EventModel(8, True)
        ctx = torch.ones(2, 8)
        p = F.one_hot(torch.zeros(2, dtype=torch.long), len(EVENTS)).float()
        a = torch.zeros(2, 8, 8)
        denoise_loss(base, net.condition(ctx, p), a, a, None).mean().backward()
        self.assertGreater(float(net.adapter.weight.grad[:, 0].abs().sum()), 0)
        with torch.no_grad():
            net.adapter.weight[:, 1] = 1
        pred, _ = generate(base, net, ctx, p, "soft", 11)
        alt, _ = generate(base, net, ctx, p, "oracle", 11, oracle=torch.ones(2, dtype=torch.long))
        self.assertTrue(torch.allclose(alt - pred, torch.ones_like(pred), atol=1e-6))

    def test_multi_uses_real_proposal(self):
        # Although proposal 0 is most probable, 1 has least expected squared error.
        x = torch.tensor([0., 1., 2.]).view(1, 3, 1, 1).expand(-1, -1, 8, 8)
        self.assertEqual(medoid(x, torch.tensor([[.4, .35, .25]])).item(), 1)
        net = EventModel(8, True)
        net.prior.copy_(torch.tensor([.5, .5, 0, 0, 0]))
        p = torch.tensor([[.1, .2, .7, 0., 0.]])
        _, trace = generate(ToyPolicy(), net, torch.zeros(1, 8), p, "multi", 51)
        self.assertAlmostEqual(trace["mass"].item(), .3, places=5)
        self.assertLess(trace["event"].item(), 2)

    def test_privileged_plan_uses_hold_and_slow_timing(self):
        other = Mock()
        other.get_last_obs.return_value = dict(agent_pos=np.ones(8))
        other.peek.return_value = np.array([[1], [.9], [.8], [.7], [.6], [.5]])
        args = SimpleNamespace(delay_agent=-1, late_agent=1, late_sub=8, slow_agent=-1)
        self.assertEqual(plan_for_agent_zero(other, 0, args), 0)
        other.peek.assert_not_called()
        self.assertEqual(plan_for_agent_zero(other, 1, args), 2)
        self.assertEqual(plan_for_agent_zero(other, 2, args), 1)
        args.slow_agent, args.slow_factor = 1, .5
        self.assertEqual(plan_for_agent_zero(other, 2, args), 2)
        self.assertEqual(planned_event(-1, [-1, -.8, -.6]), 3)


if __name__ == "__main__":
    unittest.main()
