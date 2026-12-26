"""Does the actor's last hidden layer encode the clearance around the own base? Rolls out a
checkpoint on trace.py's paired episodes, and fits ridge readouts (80/20 split by episode) from the
hidden layer to: the clearance (min of a 16-ray range sensor recoded from the obstacle slots,
features.slot_rays), the range along the commanded direction, and the goal distance (reference).

usage: readout.py CKPT [--n 36] [--skip 0]
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO / "src"))
from who_leads.envs.tidycarry import Params  # noqa: E402
from who_leads.rolecarry.bank import SceneBank, bank_name  # noqa: E402
from who_leads.rolecarry.curriculum import advanced_start  # noqa: E402
from who_leads.rolecarry.features import slot_rays  # noqa: E402
from who_leads.rolecarry.partners import RolePartner  # noqa: E402
from who_leads.rolecarry.policy import RoleCarryAgent  # noqa: E402
from who_leads.rolecarry.runner import CarryEpisode  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("ckpt")
ap.add_argument("--n", type=int, default=36)
ap.add_argument("--skip", type=float, default=0.0)
args = ap.parse_args()
torch.set_num_threads(1)
params = Params()
agent = RoleCarryAgent.load(args.ckpt, params)
X, H, Y, G = [], [], [], []
for k in range(args.n):
    rng = np.random.default_rng([5, k])
    task = ("T1", "T4", "T8")[k % 3]
    bank = SceneBank(REPO / "cache/rolecarry/banks" / bank_name(task, "eval", 0, 512))
    i = int(rng.integers(len(bank)))
    scene, routes = bank.scenes[i], bank.routes(i)
    if args.skip > 0:
        scene, _ = advanced_start(scene, routes, args.skip, params, 1.5)
    seat = int(rng.integers(2))
    partner = RolePartner(np.random.default_rng([5, k, 2]), params, pool="passive", p_dead_end=0.0)
    ep = CarryEpisode(partner, params)
    ep.reset(scene, routes, seat)
    agent.reset(scene)
    while True:
        a = agent.act(ep.view)
        if agent._age == 1:
            o = agent.last_obs[:93]
            rays = slot_rays(o, 16, 2.0, params) * 2.0
            th = np.arctan2(a[1], a[0])
            j = int(np.round(th / (2 * np.pi / 16))) % 16
            x = torch.as_tensor(agent.last_obs).unsqueeze(0)
            with torch.no_grad():
                h = agent.actor.mu[:-1](x)[0].numpy()
            X.append(agent.last_obs)
            H.append(h)
            Y.append((rays.min(), rays[j], float(np.hypot(*o[26:28])) * 5.0))
            G.append(k)
        _, _, term, trunc, _ = ep.step(a)
        if term or trunc:
            break
X, H, Y, G = map(np.asarray, (X, H, Y, G))
test = G % 5 == 0


def r2(F, y, lam=None):
    return max(_r2(F, y, x) for x in (1e-2, 1.0, 10.0, 100.0))


def _r2(F, y, lam):
    F = np.column_stack((F, np.ones(len(F))))
    A = F[~test]
    w = np.linalg.solve(A.T @ A + lam * np.eye(A.shape[1]), A.T @ y[~test])
    p = F[test] @ w
    return 1 - ((p - y[test]) ** 2).mean() / y[test].var()


print(
    f"{Path(args.ckpt).parent.name}: {len(Y)} decisions, test {test.sum()} (best of 4 ridge strengths)"
)
for c, name in enumerate(("clearance (min ray)", "ray along command", "goal distance")):
    y = np.minimum(Y[:, c], 2.0) if c < 2 else Y[:, c]
    print(f"  {name:22s} R2 from hidden {r2(H, y):.2f}   from raw obs {r2(X, y):.2f}")
