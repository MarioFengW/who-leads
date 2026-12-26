"""Evaluate a single shared 16D prediction through RoboFactory's ordinary two-arm loop."""
import os
import numpy as np
import torch
import eval_multi_dp as rf


def run():
    args = rf.tyro.cli(rf.Args)
    if os.environ.get("RF_POLICY_DEVICE") == "cpu" and not torch.cuda.is_available():
        torch.cuda.synchronize = lambda *a, **kw: None
    base = rf.DP
    joint = None
    pending = None
    pending_action = None

    class View:
        def __init__(self, task_name, checkpoint_num, data_num, id, ckpt_dir):
            nonlocal joint
            self.i = id
            if id == 0:
                joint = base(task_name, checkpoint_num, data_num, id=0, ckpt_dir=ckpt_dir)
                torch.manual_seed(int(np.asarray(args.seed).flat[0]) + 50000)

        def update_obs(self, obs):
            nonlocal pending
            if self.i == 0:
                assert pending is None
                pending = obs
            else:
                joint.update_obs({key: np.concatenate((pending[key], obs[key]), axis=-1)
                                  for key in ("agent_pos", "head_cam")})
                pending = None

        def get_action(self):
            nonlocal pending_action
            if self.i == 0:
                assert pending_action is None and pending is None
                action = joint.get_action()
                assert action.shape == (6, 16) and np.isfinite(action).all()
                pending_action = action[:, 8:]
                return action[:, :8]
            assert pending_action is not None
            action, pending_action = pending_action, None
            return action

    rf.DP = View
    rf.main(args)


if __name__ == "__main__":
    run()
