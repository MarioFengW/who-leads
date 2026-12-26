"""Cheap adaptation baseline: keep practising (PPO) with ONE new partner and measure success vs number of tries.
Start points: 'bc' (BC-13 + fresh zero residual) or a residual .zip without context (e.g. RL-1).
Partners: the held-out ones from eval_series.test_partners. Usage:
  MUJOCO_GL=egl NENV=8 python adapt_curve.py START NPARTNERS OUT.json   (checkpoints at 0,10,25,50,100,200 tries)"""
import os, sys, json, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import SubprocVecEnv, VecMonitor
from rl_env import ResidualCarryEnv
from eval_series import test_partners
BASE = os.path.dirname(os.path.abspath(__file__)); PD = os.path.join(BASE, "policies_practice"); TAG = "pr2_force_hist"
CHECK = [int(x) for x in os.environ.get("CHECK", "0,10,25,50,100,200").split(",")]; NEVAL = int(os.environ.get("NEVAL", 10))

def make(st, i):
    def f(): return ResidualCarryEnv(PD, TAG, partner_style=st, seed=500 + i)
    return f

def evaluate(model, st, n):
    env = ResidualCarryEnv(PD, TAG, partner_style=st, T=1200, seed=999); s = []
    for _ in range(n):
        o, _ = env.reset(); done = trunc = False; info = {}
        while not (done or trunc): o, r, done, trunc, info = env.step(model.predict(o, deterministic=True)[0])
        s.append(bool(info.get("is_success", False)))
    return float(np.mean(s))

if __name__ == "__main__":
    start, npart, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
    nenv = int(os.environ.get("NENV", 8)); torch.set_num_threads(1)
    parts = [p for p in test_partners(2 * npart) if p["kind"] == "held-out"][:npart]
    res = []
    for j, p in enumerate(parts):
        st = {k: v for k, v in p.items() if k != "kind"}
        venv = VecMonitor(SubprocVecEnv([make(st, i) for i in range(nenv)]), info_keywords=("is_success",))
        if start == "bc":
            model = PPO("MlpPolicy", venv, n_steps=64, batch_size=256, n_epochs=5, learning_rate=3e-4,
                        policy_kwargs=dict(net_arch=[256, 256], log_std_init=-2.5), device="cpu")
            with torch.no_grad(): model.policy.action_net.weight.mul_(0.01); model.policy.action_net.bias.zero_()
        else:
            model = PPO.load(start, env=venv, device="cpu", custom_objects=dict(n_steps=64, batch_size=256))
        curve = []
        for c in CHECK:
            while venv.episode_count < c: model.learn(total_timesteps=64 * nenv, reset_num_timesteps=False)
            curve.append((int(venv.episode_count), evaluate(model, st, NEVAL)))
            print(j, p, curve[-1], flush=True)
        venv.close(); res.append(dict(partner=p, curve=curve))
    mean = [float(np.mean([r["curve"][k][1] for r in res])) for k in range(len(CHECK))]
    json.dump(dict(start=start, checkpoints=CHECK, mean=mean, partners=res), open(out, "w"), indent=1)
    print("mean success at", CHECK, "tries:", [round(m, 2) for m in mean], flush=True)
