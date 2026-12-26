import sys, numpy as np, imageio
import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from coop_env import CoopCarry
from expert import ArmExpert
N = int(sys.argv[1]) if len(sys.argv) > 1 else 5
gif = len(sys.argv) > 2
env = CoopCarry(has_offscreen_renderer=gif)
succ = 0
for ep in range(N):
    env.reset()
    side = 1 if ep % 2 == 0 else -1
    A = ArmExpert(env, 0, side=side); B = ArmExpert(env, 1, side=side); A.partner, B.partner = B, A
    frames = []
    for t in range(450):
        a = np.concatenate([A.act(), B.act()])
        env.step(a)
        if gif and t % 3 == 0:
            f = env.sim.render(width=480, height=360, camera_name="frontview")[::-1]
            g = env.sim.render(width=480, height=360, camera_name="birdview")[::-1]
            frames.append(np.concatenate([f, g], 1))
        if env.task_success(): break
    s = env.task_success(); succ += s
    print(f"ep{ep} side={side:+d} success={s} t={t} stage=({A.k},{B.k}) pot={env.pot_pos().round(3)} tilt={env.tilt_deg():.1f} grasp=({env.grasping(0)},{env.grasping(1)}) stats={env.stats}")
    if gif and ep < 2:
        imageio.mimsave(f"expert_ep{ep}.gif", frames, fps=12)
print("success rate", succ / N)
