import sys, numpy as np, imageio
import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from coop_env import CoopCarry
from expert import ArmExpert
out = sys.argv[1]
env = CoopCarry(has_offscreen_renderer=True)
def run(ka, kb, sync, path, title):
    env.reset(); A = ArmExpert(env, 0, **ka); B = ArmExpert(env, 1, **kb)
    if sync: A.partner, B.partner = B, A
    frames = []
    for t in range(380):
        env.step(np.concatenate([A.act(), B.act()]))
        if t % 4 == 0:
            f = env.sim.render(width=360, height=270, camera_name="frontview")[::-1]
            g = env.sim.render(width=360, height=270, camera_name="birdview")[::-1]
            frames.append(np.concatenate([f, g], 1))
        if env.task_success() and t % 4 == 0:
            frames += [frames[-1]] * 8; break
    imageio.mimsave(path, frames, duration=0.12, loop=0)
    print(path, "success", env.task_success(), len(frames))
run(dict(side=1), dict(side=1), True, f"{out}/expert_success.gif", "")
run(dict(side=1), dict(side=-1), False, f"{out}/expert_mismatch_routes.gif", "")
