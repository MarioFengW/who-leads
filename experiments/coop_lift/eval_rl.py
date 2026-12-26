"""Evaluate a residual-PPO arm (arm 0 = frozen BC base + learned correction) on the same 8 partners
as evaluate2.py. 'each other' pairs the RL arm 0 with the base BC arm 1 (the residual was trained for arm 0 only).
Usage: MUJOCO_GL=egl python eval_rl.py MODEL.zip POLICY_DIR TAG N [OUT.json]"""
import os, sys, json, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from coop_env import CoopCarry
from expert import ArmExpert
from evaluate2 import PARTNERS, GraspProxy, Runner, episode, load, LAGS
from bc import Policy, select
from rl_env import RES_SCALE, EXEC

class ResidualRunner:
    def __init__(self, model, base, mode="force"):
        self.m, self.base, self.mode = model, base, mode; self.past = []; self.buf = []
    def act(self, env):
        self.past.append(select(env.obs_for(0, "force+partner"), self.mode))
        if not self.buf:
            n = len(self.past); h = np.concatenate([self.past[max(n - 1 - l, 0)] for l in LAGS])
            with torch.no_grad(): ch = self.base(torch.tensor(h, dtype=torch.float32)[None])[0].numpy()[:EXEC]
            x = np.concatenate([(h - self.base.mu.numpy()) / self.base.sd.numpy(), ch.ravel()]).astype(np.float32)
            r, _ = self.m.predict(x, deterministic=True)
            ch = ch.copy(); ch[:, :3] += RES_SCALE * np.clip(r, -1, 1); self.buf = list(ch)
        a = self.buf.pop(0).copy(); a[6] = 1.0 if a[6] > 0 else -1.0; return a

def run(args):
    model_path, d, tag, pname, n = args
    from stable_baselines3 import PPO
    torch.set_num_threads(1); sys.modules["__main__"].Policy = Policy
    model = PPO.load(model_path, device="cpu"); base = load(d, tag, 0); pb = load(d, tag, 1)
    env = CoopCarry(); rng = np.random.default_rng(7); style = PARTNERS[pname]; res = []
    for k in range(n):
        env.reset(); side = 1 if k % 2 == 0 else -1
        A = ResidualRunner(model, base)
        if style is None: B = Runner(pb, 1, "force", True)
        else: B = ArmExpert(env, 1, side=side, rng=rng, **style); B.partner = GraspProxy(env, 0)
        res.append(episode(env, A, B))
    return pname, dict(n=n, success=float(np.mean([r[0] for r in res])), tilt=float(np.mean([r[1] for r in res])),
                       hit=float(np.mean([r[2] for r in res])))

if __name__ == "__main__":
    from multiprocessing import Pool
    mp, d, tag, n = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
    with Pool(int(os.environ.get("NPROC", 4))) as p: rows = dict(p.map(run, [(mp, d, tag, k, n) for k in PARTNERS]))
    if len(sys.argv) > 5: json.dump(rows, open(sys.argv[5], "w"), indent=1)
    print({k: round(v["success"], 2) for k, v in rows.items()}, flush=True)
