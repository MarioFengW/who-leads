"""Launch RoboFactory's existing evaluator with an in-process DP adapter."""
import json
import os
from pathlib import Path
import sys

import torch
from model import Guide, Rerank

sys.path.insert(0, str(Path("policy/Diffusion-Policy").resolve()))
import eval_multi_dp as rf


def attach(base, arm, seed):
    path = os.environ.get(f"CG_ARM{arm}")
    if not path:
        return base
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    if ckpt["ego"] != arm:
        raise ValueError("Wrong arm for guide")
    guide = Guide()
    guide.load_state_dict(ckpt["state"])
    guide.to(base.device).eval()

    def trace(record):
        print("CG", json.dumps(dict(arm=arm, **record)), flush=True)

    return Rerank(base, guide, int(os.getenv("CG_K", "4")), os.getenv("CG_MODE", "guided"),
                  trace, seed * 100000 + arm * 50000)


def main():
    if not any(os.environ.get(f"CG_ARM{i}") for i in range(2)):
        raise ValueError("Set CG_ARM0 or CG_ARM1 to a guide checkpoint")
    args = rf.tyro.cli(rf.Args)
    seed = args.seed if isinstance(args.seed, int) else args.seed[0]
    torch.manual_seed(seed)

    class GuidedDP(rf.DP):
        def __init__(self, *a, id=0, **kw):
            super().__init__(*a, id=id, **kw)
            self.policy = attach(self.policy, id, seed)

    rf.DP = GuidedDP
    rf.main(args)


if __name__ == "__main__":
    main()
