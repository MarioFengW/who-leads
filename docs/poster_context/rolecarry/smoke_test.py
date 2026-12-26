"""Load the final models and play a few carries: the shortest example of using them, and a check.

uv sync --extra rolecarry
uv run --extra rolecarry python docs/poster_context/rolecarry/smoke_test.py

About one minute on one CPU core; no GPU, no display. The last line is "smoke test: OK".
Works on this branch and on a merge of this branch with origin/main (see ARENA.md, section 3).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

from who_leads.envs.tidycarry import Params, TidyCarryEnv
from who_leads.envs.tidycarry.obs import robot_view
from who_leads.envs.tidycarry.scene import scene_from_seed
from who_leads.rolecarry.agents import ComplianceAgent, RouteAgent
from who_leads.rolecarry.policy import RoleCarryAgent

MODELS = Path(__file__).resolve().parent / "models"
FINAL = ("P5H_s72", "P5H_s73", "P5H_s78", "P5H_s79")  # the final policy, four training seeds
RIGID = ("B640x4_s26", "B640x4_s27")  # baseline: only ever trained to lead


def play(end0, end1, scene) -> tuple[str, float]:
    """One carry. An agent has reset(scene) and act(view) -> (vx, vy, turn) in [-1, 1]; end0 holds
    end 0 of the bar, end1 the other. `robot_view` is all an agent gets to see."""
    env = TidyCarryEnv(scene.task, Params())
    env.reset(scene=scene)
    for agent in (end0, end1):
        agent.reset(scene)
    while True:
        raw = env.raw_state()
        action = np.stack([a.act(robot_view(raw, i)) for i, a in enumerate((end0, end1))])
        _, _, terminated, truncated, info = env.step(action)
        if terminated or truncated:
            return info["outcome"], round(float(info["time"]), 1)


def load(name: str) -> RoleCarryAgent:
    return RoleCarryAgent.load(MODELS / f"{name}.pt")


# action of each model for one fixed input: tells whether the weights are loaded correctly
WANT_ACTION = {
    "P5H_s72": (-0.487, -0.746, 1.0),
    "P5H_s73": (-1.0, 0.179, 0.871),
    "P5H_s78": (-0.541, -0.762, 1.0),
    "P5H_s79": (-0.715, -0.407, 1.0),
    "B640x4_s26": (-0.708, -0.425, 1.0),
    "B640x4_s27": (-0.996, -0.791, 1.0),
}
# outcome of each carry; times may differ by a few tenths of a second between machines
WANT_PLAY = {
    "ours + ours": "success",  # 33.1 s
    "ours + always leads": "success",  # 26.9 s
    "always leads + ours": "success",  # 42.2 s
    "ours + always follows": "success",  # 29.5 s
    "always follows + ours": "timeout",  # 45.0 s, a real failure of ours
    "only-led + always leads": "detach",  # 1.5 s: nobody yields
    "always follows + always follows": "timeout",  # 45.0 s: nobody leads
}


def main() -> None:
    torch.set_num_threads(1)
    good = True
    x = torch.as_tensor(np.random.default_rng(0).normal(0, 0.3, (1, 176)), dtype=torch.float32)
    for name in FINAL + RIGID:
        a = load(name).actor.expected_action(x)[0].numpy()
        same = np.allclose(a, WANT_ACTION[name], atol=2e-3)
        good &= same
        numbers = ", ".join(f"{v:+.3f}" for v in a)
        print(f"{name:11s} action {numbers}  {'ok' if same else 'DIFFERENT'}")
    scene = scene_from_seed("T4", 1001, layout="eval")  # the demo's room, not a test scene
    ours, rigid = load("P5H_s79"), load("B640x4_s27")
    carries = {
        "ours + ours": (ours, load("P5H_s73")),
        "ours + always leads": (ours, RouteAgent()),
        "always leads + ours": (RouteAgent(), ours),
        "ours + always follows": (ours, ComplianceAgent()),
        "always follows + ours": (ComplianceAgent(), ours),
        "only-led + always leads": (rigid, RouteAgent()),
        "always follows + always follows": (ComplianceAgent(), ComplianceAgent()),
    }
    for name, (end0, end1) in carries.items():
        outcome, t = play(end0, end1, scene)
        same = WANT_PLAY[name] == outcome
        good &= same
        print(f"{name:32s} {outcome:9s} {t:5.1f} s  {'ok' if same else 'DIFFERENT'}")
    print("smoke test:", "OK" if good else "DIFFERENT from the expected output")
    sys.exit(0 if good else 1)


if __name__ == "__main__":
    main()
