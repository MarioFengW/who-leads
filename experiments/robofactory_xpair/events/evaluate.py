"""Adapter for the existing two-Panda RoboFactory evaluator. No upstream edits."""
import json
import os
from pathlib import Path
import sys

import numpy as np
import torch
from event_model import FUTURE, LOCAL, encode, pixels, generate, load_net


class EventPolicy:
    def __init__(self, base, adapter, arm, checkpoint, seed, mode, k):
        self.base = base
        self.device, self.dtype = base.device, base.dtype
        self.net, meta = load_net(adapter, base, arm, checkpoint)
        self.arm, self.mode, self.k = arm, mode, k
        self.step, self.seed = 0, seed * 100000 + arm * 50000
        self.plan = None
        if mode == "plan" and meta["target"] != "command":
            raise ValueError("Privileged plan input requires a command adapter")

    @torch.no_grad()
    def predict_action(self, obs):
        image, q = obs["head_cam"].float(), obs["agent_pos"].float()
        if q.shape != (1, 3, 8):
            raise ValueError("Expected one three-frame Panda history")
        features, state = encode(self.base, image[0], q[0])
        prob = self.net(pixels(image[0]*255)[None], state[None]).softmax(1)
        oracle = None
        if self.mode == "plan":
            if self.plan is None:
                raise ValueError("Missing partner plan")
            oracle = torch.tensor([self.plan], device=self.device)
        sample, trace = generate(self.base, self.net, features.flatten()[None], prob,
                                 "oracle" if oracle is not None else self.mode,
                                 self.seed + self.step, self.k, oracle)
        out = self.base.normalizer["action"].unnormalize(sample)
        if not torch.isfinite(out).all():
            raise ValueError("Nonfinite action")
        record = {k: v.item() for k, v in trace.items()}
        print("EVENT", json.dumps(dict(arm=self.arm, step=self.step, mode=self.mode,
                                       prob=prob[0].tolist(), plan=self.plan,
                                       grip=[round(g, 3) for g in out[0, -FUTURE:, -1].tolist()],
                                       pos_grip=round(q[0, -1, -1].item(), 3), **record)), flush=True)
        self.step += 1
        return {"action": out[:, -FUTURE:], "action_pred": out}


def planned_event(last, grip):
    """Approximate event class from a noisy, privileged six-target plan."""
    g = np.r_[last, grip]
    # Require departure from a near-open or near-closed endpoint.
    for i, (prev, nxt) in enumerate(zip(g, g[1:])):
        if prev >= .95 and nxt < .95:
            return 1 + int(i >= 2)
        if prev <= -.95 and nxt > -.95:
            return 3 + int(i >= 2)
    return 0


def plan_for_agent_zero(partner, step, args):
    """Read the other DP's upcoming command once, before ego acts, only for plan mode."""
    if args.delay_agent == 1 and step < args.delay_steps:
        return 0
    hold = max(0, args.late_sub - step*FUTURE) if args.late_agent == 1 else 0
    if hold >= FUTURE:
        return 0
    last = partner.get_last_obs()["agent_pos"][-1]
    chunk = partner.peek()
    grip = np.r_[np.repeat(last, hold), chunk[:FUTURE-hold, -1]]
    if args.slow_agent == 1 and args.slow_factor < 1:
        # Same right endpoint choice as the evaluator's non-blended gripper.
        grip = grip[np.ceil(np.arange(1, FUTURE+1)*args.slow_factor).astype(int)-1]
    return planned_event(last, grip)


def main():
    sys.path.insert(0, str(Path("policy/Diffusion-Policy").resolve()))
    import eval_multi_dp as rf
    args = rf.tyro.cli(rf.Args)
    seed = args.seed if isinstance(args.seed, int) else args.seed[0]
    mode = os.getenv("EVENT_MODE", "soft")
    k = int(os.getenv("EVENT_K", 3))
    paths = [os.getenv(f"EVENT_ARM{i}") for i in range(2)]
    if not any(paths) or not args.ckpt_dirs or mode not in LOCAL + ("plan",):
        raise ValueError("Check EVENT_ARM0/1, --ckpt-dirs and EVENT_MODE")
    if mode == "plan" and (not paths[0] or paths[1] or args.delay_agent not in (-1, 1)
                           or args.late_agent not in (-1, 1) or args.slow_agent not in (-1, 1)
                           or not 0 < args.slow_factor <= 1):
        raise ValueError("Plan mode supports arm 0 only, perturb arm 1 only, use reactive evaluator")
    robots = {}

    class Adapted(rf.DP):
        def __init__(self, *pos, id=0, **kw):
            super().__init__(*pos, id=id, **kw)
            self.arm = id
            self.pending = None
            robots[id] = self
            if paths[id]:
                ckpt = f"{args.ckpt_dirs.split(',')[id]}/{args.checkpoint_num}.ckpt"
                self.policy = EventPolicy(self.policy, paths[id], id, ckpt, seed, mode, k)
            if id == 1:
                # Both workspace constructors reset RNGs to the training seed.
                torch.manual_seed(seed)
                np.random.seed(seed)

        def peek(self):
            if self.pending is not None:
                raise RuntimeError("Unused partner prediction")
            self.pending = super().get_action()
            return self.pending

        def get_action(self, observation=None):
            if self.pending is not None:
                action, self.pending = self.pending, None
                return action
            if self.arm == 0 and mode == "plan":
                self.policy.plan = plan_for_agent_zero(robots[1], self.policy.step, args)
            return super().get_action(observation)

    rf.DP = Adapted
    rf.main(args)


if __name__ == "__main__":
    main()
