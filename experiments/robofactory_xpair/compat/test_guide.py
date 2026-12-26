import unittest
import numpy as np
import torch
from model import Guide, Rerank
from train import windows, batch


class FakeDP:
    device = torch.device("cpu")
    dtype = torch.float32

    def predict_action(self, obs):
        x = torch.randn(len(obs["agent_pos"]), 8, 8)
        return {"action_pred": x, "action": x[:, 2:]}


class Tests(unittest.TestCase):
    def test_alignment(self):
        ends = np.array([12, 27])
        t = windows(ends, [0, 1])
        self.assertEqual(t.tolist(), [3, 4, 5, 6, 15, 16, 17, 18, 19, 20, 21])
        x = torch.arange(27)
        _, state, future = batch((ends, x, x[:, None, None].expand(-1, 2, 8)), t, "cpu")
        self.assertTrue(torch.equal(state[:, -1, 0], t-1))
        self.assertTrue(torch.equal(future[:, 0, 1, 0], t))

    def test_matched_candidates(self):
        obs = dict(head_cam=torch.rand(1, 3, 3, 64, 80), agent_pos=torch.rand(1, 3, 8))
        guide = Guide()
        rng = torch.get_rng_state()
        traces = []
        for mode in ("first", "guided"):
            policy = Rerank(FakeDP(), guide, 4, mode, traces.append)
            result = policy.predict_action(obs)
            self.assertTrue(torch.equal(result["action_pred"][:, 2:], result["action"]))
            self.assertEqual(result["action"].shape, (1, 6, 8))
        self.assertEqual(traces[0]["scores"], traces[1]["scores"])
        self.assertEqual(traces[0]["chosen"], 0)
        self.assertEqual(traces[1]["chosen"], int(np.argmax(traces[1]["scores"])))
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))

    def test_single_candidate(self):
        obs = dict(head_cam=torch.rand(1, 3, 3, 64, 80), agent_pos=torch.rand(1, 3, 8))
        policy = Rerank(FakeDP(), Guide(), 1, seed=123)
        torch.manual_seed(123)
        self.assertTrue(torch.equal(policy.predict_action(obs)["action"], FakeDP().predict_action(obs)["action"]))


if __name__ == "__main__":
    unittest.main()
