import os, sys, time, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import SubprocVecEnv, VecMonitor
from stable_baselines3.common.callbacks import CheckpointCallback
from rl_env import ResidualCarryEnv
SEED = int(os.environ.get("SEED", 0))
def make(i, d, tag):
    def f(): return ResidualCarryEnv(d, tag, seed=100 + i + 1000 * SEED, family=os.environ.get("FAMILY", "pool"),
                                    tries=int(os.environ.get("TRIES", 1)), context=os.environ.get("CONTEXT", "0") == "1",
                                    oracle=os.environ.get("ORACLE", "0") == "1", nstyles=int(os.environ.get("NSTYLES", 0)))
    return f
if __name__ == "__main__":
    d, tag, steps, out = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
    n = int(os.environ.get("NENV", os.cpu_count()))
    venv = VecMonitor(SubprocVecEnv([make(i, d, tag) for i in range(n)]), info_keywords=("is_success",))
    model = PPO("MlpPolicy", venv, n_steps=256, batch_size=256, n_epochs=5, learning_rate=float(os.environ.get("LR", 3e-4)), gamma=0.99,
                ent_coef=0.0, policy_kwargs=dict(net_arch=[256, 256], log_std_init=-2.5), verbose=1, seed=SEED if SEED else None,
                device=os.environ.get("DEVICE", "cpu"))
    # start the residual near zero so the arm initially behaves exactly like BC-13
    with torch.no_grad():
        model.policy.action_net.weight.mul_(0.01); model.policy.action_net.bias.zero_()
    ck = CheckpointCallback(save_freq=max(100000 // n, 1), save_path=out + "_ckpt", name_prefix="step")  # keep snapshots in case training collapses
    t0 = time.time(); model.learn(total_timesteps=steps, callback=ck); model.save(out)
    print("done", steps, "steps in", round(time.time() - t0), "s", flush=True)
