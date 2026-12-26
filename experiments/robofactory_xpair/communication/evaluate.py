"""Use RoboFactory's original rollout with aligned command histories and paired noise."""
import os
import numpy as np
import torch
import eval_multi_dp as rf


def run():
    args = rf.tyro.cli(rf.Args)
    mode = os.environ["CHANNEL"]
    assert mode in ("Local", "Peer")
    models = []
    base = rf.DP

    class Arm(base):
        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)
            self.index = len(models)
            models.append(self)
            original = self.runner.get_n_steps_obs

            def history():
                obs = original()
                own = obs["agent_pos"]
                if mode == "Peer":
                    other = models[1-self.index].runner
                    msg = other.stack_last_n_obs([o["agent_pos"] for o in other.obs], other.n_obs_steps)
                else:
                    msg = np.zeros_like(own)
                obs["agent_pos"] = np.concatenate((own, msg), axis=-1)
                return obs

            self.runner.get_n_steps_obs = history
            if self.index == 1:
                # Loading a workspace resets torch's seed. Seed after both loads.
                torch.manual_seed(int(np.asarray(args.seed).flat[0]) + 50000)

    rf.DP = Arm
    rf.main(args)


if __name__ == "__main__":
    run()
