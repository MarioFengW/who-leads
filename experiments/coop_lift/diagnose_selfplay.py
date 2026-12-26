"""Classify how two learned arms fail when paired with each other."""
import os, sys, json, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from coop_env import CoopCarry, OBST_POS
from evaluate2 import load, Runner, POLICIES
from bc import Policy

def classify(env, lifted_ever, t, T):
    if env.task_success(): return "success"
    if not lifted_ever: return "never lifted (waiting / no grasp)"
    if not (env.grasping(0) and env.grasping(1)): return "dropped / lost grasp"
    if env.tilt_deg() > 30: return "pot tipped"
    p = env.pot_pos()
    if p[0] < OBST_POS[0] - 0.05 and abs(p[1]) < 0.06: return "stuck before pillar (route disagreement)"
    return "stuck elsewhere (timeout)"

def job(args):
    root, pid, tag, d, mode, hist, n = args
    torch.set_num_threads(1); sys.modules["__main__"].Policy = Policy
    pa, pb = load(os.path.join(root, d), tag, 0), load(os.path.join(root, d), tag, 1)
    env = CoopCarry(); out = {}
    for k in range(n):
        env.reset(); A = Runner(pa, 0, mode, hist); B = Runner(pb, 1, mode, hist); lifted = False
        for t in range(1200):
            env.step(np.concatenate([A.act(env), B.act(env)])); lifted |= env.lifted()
            if env.task_success(): break
        c = classify(env, lifted, t, 1200); out[c] = out.get(c, 0) + 1
    return pid, out

if __name__ == "__main__":
    from multiprocessing import Pool
    root = sys.argv[1]; n = int(sys.argv[2])
    with Pool(4) as p: res = dict(p.map(job, [(root, pid, tag, d, m, h, n) for pid, tag, d, m, h in POLICIES]))
    json.dump(res, open(os.path.join(root, "selfplay_diagnosis.json"), "w"), indent=1)
    for k, v in res.items(): print(k, v, flush=True)
