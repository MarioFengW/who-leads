"""Does G_anneal's critic know, at the real start, which scenes it will crash in? V(g) over the
first second of the G_skip0 scenes (seed 5, same scene / seat / partner as trace.py), grouped by
the traced outcome; and the route's extra length over the straight line (how much detour the scene
needs)."""
import json
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO / "src")); sys.path.insert(0, str(REPO / "scripts/rolecarry"))
torch.set_num_threads(1)
from diagnose import make_subject  # noqa: E402

from who_leads.envs.tidycarry import Params  # noqa: E402
from who_leads.rolecarry.bank import SceneBank, bank_name  # noqa: E402
from who_leads.rolecarry.partners import RolePartner  # noqa: E402
from who_leads.rolecarry.policy import Critic  # noqa: E402
from who_leads.rolecarry.runner import CarryEpisode  # noqa: E402

RUN = sys.argv[1] if len(sys.argv) > 1 else "G_anneal"
D = Path(__file__).resolve().parent
ck = torch.load(REPO / f"runs/rolecarry/{RUN}/final.pt", map_location="cpu", weights_only=False)
critic = Critic(ck["critic"]["v.0.weight"].shape[1], ck["args"]["hidden"])
critic.load_state_dict(ck["critic"]); critic.eval()
outs = {e["k"]: e["outcome"] for e in json.load(open(D / "G_skip0/episodes.json")) if e["subject"] == RUN}
params = Params()
TASKS = ("T1", "T4", "T8")
rows = []
for k in range(48):
    rng = np.random.default_rng([5, k]); task = TASKS[k % 3]
    bank = SceneBank(REPO / "cache/rolecarry/banks" / bank_name(task, "eval", 0, 512))
    i = int(rng.integers(len(bank))); scene, routes = bank.scenes[i], bank.routes(i)
    seat = int(rng.integers(2))
    partner = RolePartner(np.random.default_rng([5, k, 2]), params, pool="passive", p_dead_end=0.0)
    ep = CarryEpisode(partner, params, critic_goal=True); ep.reset(scene, routes, seat)
    subj = make_subject(f"runs/rolecarry/{RUN}/final.pt", params, False); subj.reset(scene)
    vs = []
    for _ in range(25):
        with torch.no_grad():
            vs.append(float(critic(torch.as_tensor(ep.g()).unsqueeze(0))))
        ep.step(subj.act(ep.view))
    straight = float(np.hypot(*(np.asarray(scene.goal) - np.asarray(scene.start_center))))
    rows.append((outs[k], np.mean(vs), routes.value(np.asarray(scene.start_center), 0) / straight))
for o in ("success", "collision", "timeout", "detach"):
    R = np.array([r[1:] for r in rows if r[0] == o])
    if len(R):
        print(f"{RUN} {o:9s} n={len(R):2d}  V(first 1 s) {R[:,0].mean():+.2f} (sd {R[:,0].std():.2f})  route/straight {R[:,1].mean():.2f}")
