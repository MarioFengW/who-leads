"""Partner-pool demos: one arm is a 'leader' with a random style from the training pool,
the other is the adaptive expert (follows the leader's pace and waits when it stops).
We record the adaptive arm's observations and actions; roles alternate between arms."""
import os, sys, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from multiprocessing import Pool

def sample_style(rng):
    st = dict(speed=float(rng.uniform(0.6, 1.8)), delay=int(rng.integers(0, 41)))
    if rng.random() < 0.3:                       # short hesitation during the carry (<= 20 steps)
        st.update(pause_stage=int(rng.integers(4, 7)), pause_len=int(rng.integers(5, 21)))
    return st

def worker(args):
    seed, n = args
    from coop_env import CoopCarry
    from expert import ArmExpert
    rng = np.random.default_rng(seed); env = CoopCarry(); eps = []
    while len(eps) < n:
        env.reset(); side = int(rng.choice([-1, 1])); f = len(eps) % 2   # follower arm index
        st = sample_style(rng)
        FEEL = os.environ.get('FEEL') == '1'
        Fx = ArmExpert(env, f, side=side, follow=not FEEL, feel=FEEL, noise=0.08, rng=rng)
        Lx = ArmExpert(env, 1 - f, side=side, rng=rng, **st)
        Fx.partner, Lx.partner = (None if FEEL else Lx), Fx   # feel expert never looks at the partner
        O, A = [], []; done = None
        for t in range(700):
            O.append(env.obs_for(f, "force+partner")); a_f = Fx.act(); A.append(Fx.last_clean)
            a_l = Lx.act()
            env.step(np.concatenate([a_f, a_l] if f == 0 else [a_l, a_f]))
            if env.task_success() and done is None: done = t
            if done is not None and t >= done + 10: break
        if done is not None:
            eps.append(dict(arm=f, obs=np.array(O, np.float32), act=np.array(A, np.float32), side=side, style=st))
    return eps

if __name__ == "__main__":
    N = int(sys.argv[1]); out = sys.argv[2]
    with Pool(4) as p: eps = sum(p.map(worker, [(2000 + k, N // 4) for k in range(4)]), [])
    np.save(out, np.array(eps, dtype=object), allow_pickle=True)
    print("saved", len(eps), "mean len", np.mean([len(e["act"]) for e in eps]))
