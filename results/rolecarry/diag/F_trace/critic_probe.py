"""Does a run's critic value the goal? Usage: critic_probe.py RUN SUBJECT... Run subjects from 80 % starts with a passive partner
and read the run's critic V(g) at every decision: V against straight distance to the goal, and V
while inside the success radius and still (the hold the success rule needs) vs outside."""
import json, sys
from pathlib import Path
import numpy as np, torch
REPO = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO / "src")); sys.path.insert(0, str(REPO / "scripts/rolecarry"))
torch.set_num_threads(1)
from diagnose import make_subject
from who_leads.envs.tidycarry import Params
from who_leads.rolecarry.bank import SceneBank, bank_name
from who_leads.rolecarry.curriculum import advanced_start
from who_leads.rolecarry.partners import RolePartner
from who_leads.rolecarry.policy import Critic
from who_leads.rolecarry.runner import CarryEpisode

RUN = sys.argv[1]
ck = torch.load(REPO / f"runs/rolecarry/{RUN}/final.pt", map_location="cpu", weights_only=False)
gd = ck["critic"]["v.0.weight"].shape[1]
cg = bool(ck["args"].get("critic_goal", False))
critic = Critic(gd, ck["args"]["hidden"]); critic.load_state_dict(ck["critic"]); critic.eval()
params = Params()
TASKS = ("T1", "T4", "T8")
rows = []
for subj_name in sys.argv[2:]:
    for k in range(int(12)):
        rng = np.random.default_rng([5, k]); task = TASKS[k % 3]
        bank = SceneBank(REPO / "cache/rolecarry/banks" / bank_name(task, "eval", 0, 512))
        i = int(rng.integers(len(bank))); scene, routes = bank.scenes[i], bank.routes(i)
        scene, _ = advanced_start(scene, routes, 0.8, params, 1.5)
        seat = int(rng.integers(2))
        partner = RolePartner(np.random.default_rng([5, k, 2]), params, pool="passive", p_dead_end=0.0)
        ep = CarryEpisode(partner, params, critic_goal=cg); ep.reset(scene, routes, seat)
        subj = make_subject(subj_name, params, False); subj.reset(scene)
        goal = np.asarray(scene.goal); hold = 0.0
        while True:
            with torch.no_grad():
                v = float(critic(torch.as_tensor(ep.g()).unsqueeze(0)))
            raw = ep.env.raw_state(); bar = raw["bar_pos"][:2]
            e = float(np.hypot(*(bar - goal))); sp = float(np.hypot(*raw["bar_vel"][:2]))
            hold = hold + 0.04 if (e < 0.25 and sp < 0.05) else 0.0
            rows.append((subj_name.split("/")[-2] if "/" in subj_name else subj_name, k, e, sp, hold, v))
            _, r, te, tr, info = ep.step(subj.act(ep.view))
            if te or tr:
                rows.append((rows[-1][0], k, -1, -1, -1, float("nan"), info["outcome"])); break
names = sorted({r[0] for r in rows})
for n in names:
    R = np.array([r[2:6] for r in rows if r[0] == n and len(r) == 6])
    outs = [r[6] for r in rows if r[0] == n and len(r) == 7]
    print(f"== critic {RUN} on {n}: outcomes {dict((o, outs.count(o)) for o in set(outs))}")
    for lo, hi in ((2, 9), (1, 2), (0.5, 1), (0.25, 0.5), (0, 0.25)):
        m = (R[:, 0] >= lo) & (R[:, 0] < hi)
        if m.any():
            print(f"   dist [{lo},{hi}) n={m.sum():5d} V={R[m,3].mean():+.3f}")
    for lo, hi in ((0, 0.04), (0.04, 0.5), (0.5, 1.0), (1.0, 1.5), (1.5, 2.1)):
        m = (R[:, 0] < 0.25) & (R[:, 2] >= lo) & (R[:, 2] < hi) & (R[:, 2] > 0 if lo > 0 else True)
        if lo == 0:
            m = (R[:, 0] < 0.25) & (R[:, 2] == 0)
        if m.any():
            print(f"   in radius, hold [{lo},{hi}) s n={m.sum():5d} V={R[m,3].mean():+.3f}")
