"""Stage B, Q6: how fast can the arm tell a leader from a follower, and from which signal?
Runs a policy (arm 0) against role test partners, records what arm 0 can sense every decision (0.25 s),
then fits a simple classifier (logistic regression, 5-fold CV) on the first k decisions after arm 0's
grasp, for each signal group separately: own wrist force/torque, pot motion, own hand motion.
Usage: MUJOCO_GL=egl NPROC=12 python probe_identify.py MODEL.zip NPARTNERS OUT.npz
       python probe_identify.py --analyse OUT.npz"""
import os, sys, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
KMAX = 24   # decisions after grasp (6 s)

def run(args):
    import torch
    from rl_env import ResidualCarryEnv
    from stable_baselines3 import PPO
    model_path, j, style = args
    torch.set_num_threads(1)
    m = PPO.load(model_path, device="cpu"); base = os.path.dirname(os.path.abspath(__file__))
    st = {k: v for k, v in style.items() if k != "kind"}
    env = ResidualCarryEnv(os.path.join(base, "policies_practice"), "pr2_force_hist", partner_style=st, T=1200,
                           seed=5000 + j, family="role", tries=1)
    o, _ = env.reset(); e = env.env; rows = []; g0 = None; done = trunc = False; info = {}
    while not (done or trunc):
        o, r, done, trunc, info = env.step(m.predict(o, deterministic=True)[0])
        p = e.pot_pos()
        rows.append(np.concatenate([e.eef_force(0), e.eef_torque(0), p, [e.tilt_deg()], e.eef_pos(0)]).astype(np.float32))
        if g0 is None and e.grasping(0): g0 = len(rows) - 1
    rows = np.array(rows); g0 = g0 or 0
    w = rows[g0:g0 + KMAX]
    if len(w) < KMAX: w = np.concatenate([w, np.repeat(w[-1:], KMAX - len(w), 0)])
    return j, w, int(style["role"] == "leader"), int(style.get("side", 0)), bool(info.get("is_success", False))

GROUPS = {"wrist force/torque": slice(0, 6), "pot motion": slice(6, 10), "own hand": slice(10, 13)}

def logreg_cv(X, y, folds=5, l2=1e-2, it=400, seed=0):
    rng = np.random.default_rng(seed); idx = rng.permutation(len(y)); acc = []
    for f in range(folds):
        te = idx[f::folds]; tr = np.setdiff1d(idx, te)
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6; A = (X[tr] - mu) / sd; B = (X[te] - mu) / sd
        w = np.zeros(A.shape[1]); b = 0.0
        for _ in range(it):
            p = 1 / (1 + np.exp(-(A @ w + b))); g = p - y[tr]
            w -= 0.1 * (A.T @ g / len(tr) + l2 * w); b -= 0.1 * g.mean()
        acc.append(np.mean(((B @ w + b) > 0) == y[te]))
    return float(np.mean(acc))

def analyse(path):
    d = np.load(path); W, y = d["W"], d["role"]
    print(f"{len(y)} runs, {int(y.sum())} leaders; policy success {d['success'].mean():.2f}")
    ks = [1, 2, 4, 6, 8, 12, 16, 24]
    print("decisions after grasp:", " ".join(f"{k*0.25:5.2f}s" for k in ks))
    for name, sl in list(GROUPS.items()) + [("all", slice(0, 13))]:
        accs = []
        for k in ks:
            X = W[:, :k, sl]; X = np.concatenate([X - X[:, :1], X[:, -1:]], 1).reshape(len(y), -1)   # changes since grasp + current
            accs.append(logreg_cv(X, y.astype(float)))
        print(f"{name:20s}", " ".join(f"{a:5.2f}" for a in accs), flush=True)

if __name__ == "__main__":
    if sys.argv[1] == "--analyse": analyse(sys.argv[2]); sys.exit()
    from multiprocessing import Pool
    os.environ.setdefault("FAMILY", "role")
    from eval_series import test_role_partners
    mp, n, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
    parts = test_role_partners(n, seed=777)
    with Pool(int(os.environ.get("NPROC", 8))) as p: res = p.map(run, [(mp, j, parts[j]) for j in range(n)])
    res.sort(key=lambda r: r[0])
    np.savez(out, W=np.array([r[1] for r in res]), role=np.array([r[2] for r in res]),
             side=np.array([r[3] for r in res]), success=np.array([r[4] for r in res]))
    analyse(out)
