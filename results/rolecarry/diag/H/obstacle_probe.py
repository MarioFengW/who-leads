"""Does the actor use the obstacle slots? Replays trace.py's paired episodes (same scene, seat and
partner seed for episode k) with a checkpoint and, at every decision, compares the executed action
E[clip(a)] with the action on the same observation with parts blanked:
    obst   the 8 obstacle slots (obs 29-92) zeroed, as if the room were empty
    near   only the nearest slot zeroed (the others shift up, as the observation would list them)
    goal   the goal vector (26-28) zeroed (reference: a part the policy surely uses)
    all    the slots zeroed and the rays (features.slot_rays, if the actor has them) set to free
Reports |delta a| (L2 over the 3 action numbers) by own-base clearance band, and per collision
episode over the last 2 s.

usage: obstacle_probe.py CKPT --skip S --n N [--seed 5]
"""

import argparse
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts/rolecarry"))
sys.path.insert(0, str(Path(__file__).parent))
from who_hit import base_points  # noqa: E402

from who_leads.envs.tidycarry import Params  # noqa: E402
from who_leads.envs.tidycarry.scene import _shape_distance  # noqa: E402
from who_leads.rolecarry.bank import SceneBank, bank_name  # noqa: E402
from who_leads.rolecarry.curriculum import advanced_start  # noqa: E402
from who_leads.rolecarry.partners import RolePartner  # noqa: E402
from who_leads.rolecarry.policy import RoleCarryAgent  # noqa: E402
from who_leads.rolecarry.runner import CarryEpisode  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("ckpt")
ap.add_argument("--skip", type=float, default=0.0)
ap.add_argument("--n", type=int, default=24)
ap.add_argument("--seed", type=int, default=5)
args = ap.parse_args()
torch.set_num_threads(1)
params = Params()
agent = RoleCarryAgent.load(args.ckpt, params)
E = agent.actor.expected_action
NR = agent.features.config.rays
PARTS = ("obst", "near", "goal", "all")


def blank(x, part):
    y = x.clone()
    if part == "obst":
        y[:, 29:93] = 0
    elif part == "near":
        y[:, 29:85] = x[:, 37:93]
        y[:, 85:93] = 0
    elif part == "goal":
        y[:, 26:29] = 0
    elif part == "all":  # slots zeroed and the rays (if any) set to free
        y[:, 29:93] = 0
        if NR:
            y[:, -NR:] = 1.0
    return y


bands = defaultdict(lambda: defaultdict(list))
for k in range(args.n):
    rng = np.random.default_rng([args.seed, k])
    task = ("T1", "T4", "T8")[k % 3]
    bank = SceneBank(REPO / "cache/rolecarry/banks" / bank_name(task, "eval", 0, 512))
    i = int(rng.integers(len(bank)))
    scene, routes = bank.scenes[i], bank.routes(i)
    if args.skip > 0:
        scene, _ = advanced_start(scene, routes, args.skip, params, 1.5)
    seat = int(rng.integers(2))
    partner = RolePartner(
        np.random.default_rng([args.seed, k, 2]), params, pool="passive", p_dead_end=0.0
    )
    ep = CarryEpisode(partner, params, record=False)
    ep.reset(scene, routes, seat)
    agent.reset(scene)
    shapes = scene.all_walls() + scene.obstacles
    rows = []
    while True:
        a = agent.act(ep.view)
        if agent._age == 1:  # a fresh decision (not a held one)
            x = torch.as_tensor(agent.last_obs).unsqueeze(0)
            with torch.no_grad():
                a0 = E(x)
                d = {p: float((E(blank(x, p)) - a0).norm()) for p in PARTS}
            pose = ep.view.pose
            clr = float(_shape_distance(base_points(pose[0], pose[1], pose[2]), shapes).min())
            rows.append((ep.env.raw_state()["time"], clr, d))
        _, _, term, trunc, info = ep.step(a)
        if term or trunc:
            break
    out = info["outcome"]
    for t, clr, d in rows:
        b = "<0.3" if clr < 0.3 else "0.3-0.6" if clr < 0.6 else "0.6-1.2" if clr < 1.2 else ">1.2"
        for p, v in d.items():
            bands[(out == "collision", b)][p].append(v)
    if out == "collision":
        last = [r for r in rows if r[0] > rows[-1][0] - 2.0]
        print(
            f"ep{k:04d} {task} collision at {rows[-1][0]:.1f}s  last 2 s: clear {last[0][1]:.2f}->{last[-1][1]:.2f}  "
            + "  ".join(f"{p} {np.mean([r[2][p] for r in last]):.2f}" for p in PARTS)
        )
print("\n|delta a| by own-base clearance (collision episodes / others)")
for col, b in sorted(
    bands, key=lambda z: (z[0], ["<0.3", "0.3-0.6", "0.6-1.2", ">1.2"].index(z[1]))
):
    v = bands[(col, b)]
    print(
        f"  {'coll' if col else 'other'} {b:8s} n={len(v['obst']):4d}  "
        + "  ".join(f"{p} {np.mean(v[p]):.3f}" for p in v)
    )
