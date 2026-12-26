"""Evaluate learned arms against scripted partners from the training pool and held-out partners.
The learned arm is arm 0; the scripted partner (arm 1) waits until arm 0 has grasped, then
moves in its own style. 'each other' pairs the learned arm 0 and arm 1 policies."""
import os, sys, json, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from coop_env import CoopCarry
from expert import ArmExpert
from bc import Policy, select
from bc_pool import LAGS
EXEC = 5

PARTNERS = {
  "each other": None,
  "pool: 1.0x": dict(speed=1.0), "pool: 1.5x": dict(speed=1.5), "pool: late 30": dict(delay=30),
  "held-out: fast 2.0x": dict(speed=2.0), "held-out: very late 70": dict(delay=70),
  "held-out: pause 40 mid-carry": dict(pause_stage=5, pause_len=40), "held-out: slow 0.5x": dict(speed=0.5),
}

class GraspProxy:
    """Lets a scripted partner wait for the learned arm's grasp without seeing anything else."""
    def __init__(self, env, i): self.env, self.i = env, i
    @property
    def k(self): return 99 if self.env.grasping(self.i) else 0

def load(d, tag, arm):
    p = os.path.join(d, f"{tag}_arm{arm}.pt")
    obj = torch.load(p, weights_only=False)
    if isinstance(obj, dict):
        pol = Policy(int(obj.pop("_din"))); pol.load_state_dict(obj); return pol
    return obj

class Runner:
    def __init__(self, pol, arm, mode, hist):
        self.pol, self.arm, self.mode, self.hist = pol, arm, mode, hist; self.buf = []; self.past = []
    def act(self, env):
        o = select(env.obs_for(self.arm, "force+partner"), self.mode)
        self.past.append(o)
        if not self.buf:
            if self.hist:
                n = len(self.past); o = np.concatenate([self.past[max(n - 1 - l, 0)] for l in LAGS])
            with torch.no_grad(): ch = self.pol(torch.tensor(o, dtype=torch.float32)[None])[0].numpy()
            self.buf = list(ch[:EXEC])
        a = self.buf.pop(0).copy(); a[6] = 1.0 if a[6] > 0 else -1.0; return a

def episode(env, A, B, T=1200):
    for t in range(T):
        aA = A.act(env); aB = B.act(env) if isinstance(B, Runner) else B.act()
        env.step(np.concatenate([aA, aB]))
        if env.task_success(): break
    return env.task_success(), env.stats["max_tilt_deg"], env.stats["obstacle_hits"] > 0

def run_policy(args):
    d, tag, mode, hist, n = args[:5]; names = args[5] if len(args) > 5 else list(PARTNERS)
    torch.set_num_threads(1); sys.modules["__main__"].Policy = Policy
    pa, pb = load(d, tag, 0), load(d, tag, 1)
    env = CoopCarry(); rng = np.random.default_rng(7); rows = {}
    for pname in names:
        style = PARTNERS[pname]
        res = []
        for k in range(n):
            env.reset(); side = 1 if k % 2 == 0 else -1
            A = Runner(pa, 0, mode, hist)
            if style is None: B = Runner(pb, 1, mode, hist)
            else:
                B = ArmExpert(env, 1, side=side, rng=rng, **style); B.partner = GraspProxy(env, 0)
            res.append(episode(env, A, B))
        rows[pname] = dict(n=n, success=float(np.mean([r[0] for r in res])), tilt=float(np.mean([r[1] for r in res])),
                           hit=float(np.mean([r[2] for r in res])))
    return tag, rows

POLICIES = [  # (id, tag, dir, mode, history)
  ("BC-1", "blind", "policies", "blind", False), ("BC-3", "force", "policies", "force", False),
  ("BC-6", "pool_blind", "policies_pool", "blind", False), ("BC-7", "pool_blind_hist", "policies_pool", "blind", True),
  ("BC-8", "pool_force", "policies_pool", "force", False), ("BC-9", "pool_force_hist", "policies_pool", "force", True),
  ("BC-12", "pr1_force_hist", "policies_practice", "force", True), ("BC-13", "pr2_force_hist", "policies_practice", "force", True),
  ("BC-10", "pool_force_hist", "policies_feel", "force", True), ("BC-11", "pool_blind_hist", "policies_feel", "blind", True),
]
if os.environ.get("POLDIR"):   # seed replicates: BC-13 and BC-10 retrained in one folder (see run_seed.sh)
    _d = os.environ["POLDIR"]
    POLICIES = [("BC-13", "pr2_force_hist", _d, "force", True), ("BC-10", "pool_force_hist", os.path.join(_d, "feel"), "force", True)]
if os.environ.get("ONLY"): POLICIES = [p for p in POLICIES if p[0] in os.environ["ONLY"].split(",")]

if __name__ == "__main__":
    from multiprocessing import Pool
    root = sys.argv[1]; n = int(sys.argv[2])
    # one job per (policy, partner) so many cores are used
    jobs = [(os.path.join(root, d), tag, m, h, n, [pn]) for _, tag, d, m, h in POLICIES for pn in PARTNERS]
    res = {}
    with Pool(int(os.environ.get("NPROC", 4))) as p:
        for tag, rows in p.map(run_policy, jobs): res.setdefault(tag, {}).update(rows)
    json.dump(res, open(os.path.join(root, os.environ.get("OUT", "eval2_results.json")), "w"), indent=1)
    for pid, tag, *_ in POLICIES:
        print(pid, tag, {k: round(v["success"], 2) for k, v in res[tag].items()}, flush=True)
