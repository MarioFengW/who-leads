"""Generate joint demos: both arms scripted with a shared, randomly sampled style
(route side, speed) and privileged sync. Saves per-arm observations and actions."""
import os, sys, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from multiprocessing import Pool

def worker(args):
    seed, n = args
    from coop_env import CoopCarry
    from expert import ArmExpert
    rng = np.random.default_rng(seed)
    env = CoopCarry()
    eps = []
    while len(eps) < n:
        env.reset()
        side = rng.choice([-1, 1]); speed = rng.uniform(0.6, 1.4)
        A = ArmExpert(env, 0, side=side, speed=speed, noise=0.08, rng=rng)
        B = ArmExpert(env, 1, side=side, speed=speed, noise=0.08, rng=rng)
        A.partner, B.partner = B, A
        rec = {k: [] for k in ["obs0", "obs1", "act0", "act1"]}
        done_t = None
        for t in range(450):
            o0 = env.obs_for(0, "force+partner"); o1 = env.obs_for(1, "force+partner")
            a0 = A.act(); a1 = B.act()
            rec["obs0"].append(o0); rec["obs1"].append(o1)
            rec["act0"].append(A.last_clean); rec["act1"].append(B.last_clean)
            env.step(np.concatenate([a0, a1]))
            if env.task_success() and done_t is None: done_t = t
            if done_t is not None and t >= done_t + 10: break
        if done_t is not None:
            eps.append({k: np.array(v, dtype=np.float32) for k, v in rec.items()} | {"side": side, "speed": speed})
    return eps

if __name__ == "__main__":
    N = int(sys.argv[1]); out = sys.argv[2]
    per = [(1000 + k, N // 4) for k in range(4)]
    with Pool(4) as p: eps = sum(p.map(worker, per), [])
    np.save(out, np.array(eps, dtype=object), allow_pickle=True)
    print("saved", len(eps), "episodes, mean length", np.mean([len(e["act0"]) for e in eps]))
