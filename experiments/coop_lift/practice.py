"""Practice round (self-imitation): run a learned policy with partners from the TRAINING pool
(and with itself), keep only the successful runs, and save the learned arms' own observations
and executed actions in the same format as the demos. No expert is involved."""
import os, sys, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from coop_env import CoopCarry
from expert import ArmExpert
from evaluate2 import load, Runner, GraspProxy
from gen_pool_demos import sample_style
from bc import Policy

def worker(args):
    d, tag, mode, hist, seed, n, T = args
    torch.set_num_threads(1); sys.modules["__main__"].Policy = Policy
    pols = [load(d, tag, 0), load(d, tag, 1)]
    rng = np.random.default_rng(seed); env = CoopCarry(); kept = []; tried = 0
    while tried < n:
        tried += 1; env.reset(); side = int(rng.choice([-1, 1]))
        selfplay = rng.random() < 0.25
        learners = [0, 1] if selfplay else [int(rng.integers(2))]
        R = {i: Runner(pols[i], i, mode, hist) for i in learners}
        if not selfplay:
            j = 1 - learners[0]; S = ArmExpert(env, j, side=side, rng=rng, **sample_style(rng)); S.partner = GraspProxy(env, learners[0])
        rec = {i: ([], []) for i in learners}; done = None
        for t in range(T):
            acts = {}
            for i in learners:
                rec[i][0].append(env.obs_for(i, "force+partner")); acts[i] = R[i].act(env); rec[i][1].append(acts[i])
            if not selfplay: acts[j] = S.act()
            env.step(np.concatenate([acts[0], acts[1]]))
            if env.task_success() and done is None: done = t
            if done is not None and t >= done + 10: break
        if done is not None:
            for i in learners:
                kept.append(dict(arm=i, obs=np.array(rec[i][0], np.float32), act=np.array(rec[i][1], np.float32), side=side, style="practice"))
    return kept, tried

if __name__ == "__main__":
    from multiprocessing import Pool
    d, tag, mode, hist, n, out = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4] == "1", int(sys.argv[5]), sys.argv[6]
    S = int(os.environ.get("SEED", 0)); W = int(os.environ.get("NPROC", 4))
    # SEED=0 keeps the original (phase 5) seeds; other seeds give independent practice runs
    seeds = [3000 + k + 10 * len(out) for k in range(W)] if S == 0 else [50000 + 1000 * S + k for k in range(W)]
    with Pool(W) as p: res = p.map(worker, [(d, tag, mode, hist, seeds[k], n // W, 700) for k in range(W)])
    kept = sum([r[0] for r in res], []); tried = sum(r[1] for r in res)
    np.save(out, np.array(kept, dtype=object), allow_pickle=True)
    print(f"practice: {tried} runs, kept {len(kept)} arm-trajectories", flush=True)
