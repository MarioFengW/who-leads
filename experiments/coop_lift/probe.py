"""Sanity check that the task really needs coordination: pair experts with different styles and no sync."""
import sys, numpy as np
import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from coop_env import CoopCarry
from expert import ArmExpert
env = CoopCarry()
cases = {
 "same route, synced":        (dict(side=1), dict(side=1), True),
 "same route, no sync":       (dict(side=1), dict(side=1), False),
 "opposite routes, no sync":  (dict(side=1), dict(side=-1), False),
 "speed 1.0 vs 0.5, no sync": (dict(side=1), dict(side=1, speed=0.5), False),
 "B starts 40 steps late, no sync": (dict(side=1), dict(side=1, delay=40), False),
}
for name, (ka, kb, sync) in cases.items():
    res = []
    for ep in range(4):
        env.reset(); A = ArmExpert(env, 0, **ka); B = ArmExpert(env, 1, **kb)
        if sync: A.partner, B.partner = B, A
        for t in range(450):
            env.step(np.concatenate([A.act(), B.act()]))
            if env.task_success(): break
        res.append((env.task_success(), env.stats["max_tilt_deg"], env.grasping(0) and env.grasping(1)))
    print(f"{name:34s} success {sum(r[0] for r in res)}/4  max tilt {np.mean([r[1] for r in res]):5.1f} deg  still holding {sum(r[2] for r in res)}/4")
