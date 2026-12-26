"""Stage B, Q4: partners whose correct response is opposite.
  leader L / leader R : a scripted arm that insists on its own route side (you must follow it)
  follower            : grasps and lifts, then only moves where it is pushed (you must lead)
How do existing arms do against each? Usage: python probe_roles.py N [ids, e.g. RL-1,BC-13,BC-10]"""
import os, sys, json, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from coop_env import CoopCarry
from expert import ArmExpert
from partners_v2 import FollowerPartner
from evaluate2 import GraspProxy, Runner, load, episode
from bc import Policy

ROLE_PARTNERS = {"leader L": lambda e, rng: ArmExpert(e, 1, side=1, rng=rng),
                 "leader R": lambda e, rng: ArmExpert(e, 1, side=-1, rng=rng),
                 "follower": lambda e, rng: FollowerPartner(e, 1, side=1, rng=rng)}
ARMS = {"RL-1": ("rl", "rl_models/rl1_pc.zip", "policies_practice", "pr2_force_hist"),
        "BC-13": ("bc", None, "policies_practice", "pr2_force_hist"),
        "BC-10": ("bc", None, "policies_feel", "pool_force_hist"),
        "expert L": ("expert", 1, None, None), "expert R": ("expert", -1, None, None)}

def make_arm(name, env):
    kind, a, d, tag = ARMS[name]
    if kind == "expert":
        A = ArmExpert(env, 0, side=a); A.partner = None
        class W:
            def act(self, env): return A.act()
        return W()
    pol = load(d, tag, 0)
    if kind == "bc": return Runner(pol, 0, "force", True)
    from stable_baselines3 import PPO
    from eval_rl import ResidualRunner
    return ResidualRunner(PPO.load(a, device="cpu"), pol)

def job(args):
    arm, pname, n = args
    torch.set_num_threads(1); sys.modules["__main__"].Policy = Policy
    env = CoopCarry(); rng = np.random.default_rng(11); res = []
    for k in range(n):
        env.reset(); A = make_arm(arm, env)
        B = ROLE_PARTNERS[pname](env, rng); B.partner = GraspProxy(env, 0)
        s, tilt, hit = episode(env, A, B)
        res.append((s, env.stats["route"], env.pot_pos()[0]))
    return arm, pname, dict(n=n, success=float(np.mean([r[0] for r in res])),
                            route=[int(r[1]) for r in res], final_x=float(np.mean([r[2] for r in res])))

if __name__ == "__main__":
    from multiprocessing import Pool
    n = int(sys.argv[1]); arms = sys.argv[2].split(",") if len(sys.argv) > 2 else ["RL-1", "BC-13", "BC-10"]
    jobs = [(a, p, n) for a in arms for p in ROLE_PARTNERS]
    with Pool(int(os.environ.get("NPROC", 4))) as pool: out = pool.map(job, jobs)
    res = {}
    for a, p, r in out: res.setdefault(a, {})[p] = r
    json.dump(res, open(os.environ.get("OUT", "probe_roles.json"), "w"), indent=1)
    for a in arms: print(a, {p: (round(r["success"], 2), round(r["final_x"], 2)) for p, r in res[a].items()}, flush=True)
