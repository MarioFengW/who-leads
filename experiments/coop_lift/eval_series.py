"""Few-try adaptation benchmark: each test partner is met for TRIES tries in a row; report success per try.
Policies: 'bc' = BC-13 alone (zero residual), or a residual PPO .zip (with or without the partner-summary context).
Test partners have hidden carry height (lift) and detour width; half are new samples inside the training
range, half are outside it (held-out extremes). Usage:
  MUJOCO_GL=egl NPROC=8 python eval_series.py MODEL_or_bc NPARTNERS TRIES OUT.json"""
import os, sys, json, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rl_env import ResidualCarryEnv, NCTX, NORACLE
from gen_pool_demos import sample_style

def test_partners(n, seed=12345):
    rng = np.random.default_rng(seed); out = []
    for j in range(n):
        st = sample_style(rng)
        if j % 2 == 0:   # inside training range, new sample
            st.update(lift=float(rng.uniform(0.04, 0.16)), detour=float(rng.uniform(0.08, 0.20)), kind="in-range")
        else:            # outside training range on at least one preference
            if rng.random() < 0.5: st.update(lift=float(rng.uniform(0.165, 0.19)), detour=float(rng.uniform(0.08, 0.20)))
            else: st.update(lift=float(rng.uniform(0.04, 0.16)), detour=float(rng.uniform(0.065, 0.08)))
            st["kind"] = "held-out"
        out.append(st)
    return out

def test_role_partners(n, seed=12345):
    """Stage B: half leaders (side +-1), half followers. Even j: timing inside the training pool;
    odd j: held-out timing (slow 0.4-0.55x, fast 1.9-2.2x, or late 50-80 steps)."""
    rng = np.random.default_rng(seed); out = []
    for j in range(n):
        st = sample_style(rng); st["role"] = "leader" if (j // 2) % 2 == 0 else "follower"
        st["side"] = 1 if (j // 4) % 2 == 0 else -1
        if j % 2 == 0: st["kind"] = "in-range"
        else:
            c = rng.integers(3)
            if c == 0: st["speed"] = float(rng.uniform(0.4, 0.55))
            elif c == 1: st["speed"] = float(rng.uniform(1.9, 2.2))
            else: st["delay"] = int(rng.integers(50, 81))
            st["kind"] = "held-out"
        out.append(st)
    return out

FAMILY = os.environ.get("FAMILY", "pref")

def run(args):
    model_path, j, style, tries = args
    torch.set_num_threads(1)
    m = None; ctx = False
    if model_path != "bc":
        from stable_baselines3 import PPO
        m = PPO.load(model_path, device="cpu")
    st = {k: v for k, v in style.items() if k != "kind"}
    base = os.path.dirname(os.path.abspath(__file__))
    probe = ResidualCarryEnv(os.path.join(base, "policies_practice"), "pr2_force_hist")
    extra = 0 if m is None else m.observation_space.shape[0] - probe.observation_space.shape[0]
    ctx = extra in (NCTX, NCTX + NORACLE); orc = extra in (NORACLE, NCTX + NORACLE)
    env = ResidualCarryEnv(os.path.join(base, "policies_practice"), "pr2_force_hist", partner_style=st,
                           T=1200, seed=1000 + j, family=FAMILY, tries=tries, context=ctx, oracle=orc)
    res = []
    for k in range(tries):
        o, _ = env.reset(); done = trunc = False; info = {}
        while not (done or trunc):
            a = np.zeros(3) if m is None else m.predict(o, deterministic=True)[0]
            o, r, done, trunc, info = env.step(a)
        res.append(dict(success=bool(info.get("is_success", False)), tilt=float(env.env.stats["max_tilt_deg"]),
                        hit=bool(env.env.stats["obstacle_hits"] > 0)))
    return j, style["kind"], res

if __name__ == "__main__":
    from multiprocessing import Pool
    mp, n, tries, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
    parts = test_role_partners(n) if FAMILY == "role" else test_partners(n)
    with Pool(int(os.environ.get("NPROC", 4))) as p:
        rows = p.map(run, [(mp, j, parts[j], tries) for j in range(n)])
    summ = {}
    for kind in ("in-range", "held-out", "all"):
        rr = [r for _, kd, r in rows if kind == "all" or kd == kind]
        summ[kind] = [float(np.mean([r[k]["success"] for r in rr])) for k in range(tries)]
    if FAMILY == "role":
        for role in ("leader", "follower"):
            rr = [r for (j, _, r) in rows if parts[j]["role"] == role]
            summ[role] = [float(np.mean([r[k]["success"] for r in rr])) for k in range(tries)]
    json.dump(dict(model=mp, partners=parts, rows=rows, success_by_try=summ), open(out, "w"), indent=1)
    for k, v in summ.items(): print(k, "success by try:", [round(x, 2) for x in v], flush=True)
