"""Eval-only 2D path plot of a saved sb3_pair model (deterministic policy).

usage: sb3_paths.py RUN_DIR[:STEPS] OUT_PNG --mode both [--any-direction] [--episodes 4]
       [--recurrent] [--seed 2026]
Episodes use random start/goal draws (any-direction) or random spots on the dock line.
"""
import argparse
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, "scripts/carry3d")
from sb3_pair import FAILURES, PairEnv, sample_start_goal  # noqa: E402
from sb3_stranger_eval import _load as load  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("model")
p.add_argument("out")
p.add_argument("--mode", default="both")
p.add_argument("--any-direction", action="store_true")
p.add_argument("--episodes", type=int, default=4)
p.add_argument("--recurrent", action="store_true")
p.add_argument("--seed", type=int, default=2026)
a = p.parse_args()
if a.recurrent:
    import sb3_stranger_eval
    from sb3_contrib import RecurrentPPO
    sb3_stranger_eval.PPO = RecurrentPPO
model, vn = load(a.model)
from sb3_pair import refuse_post_range  # noqa: E402
refuse_post_range(vn, 'sb3_paths', a.model.partition(':')[0])
rng = np.random.default_rng(a.seed)
fig, ax = plt.subplots(figsize=(8, 5))
for i in range(a.episodes):
    if a.any_direction:
        s, g = sample_start_goal(rng)
        env = PairEnv(a.seed * 100 + i, 4.8, 0.25, 1.0, info_mode=a.mode,
                      start_goal=(*s, *g))
    else:
        env = PairEnv(a.seed * 100 + i, 4.8, 0.25, 1.0, info_mode=a.mode,
                      goal_y=float(rng.uniform(-0.9, 0.9)))
    obs, _ = env.reset()
    xy = [env.lane.env.telemetry().bar_pose[:2].copy()]
    state, start = None, np.ones(2, dtype=bool)
    while True:
        if a.recurrent:
            act, state = model.predict(vn.normalize_obs(obs), state=state,
                                       episode_start=start, deterministic=True)
            start = np.zeros(2, dtype=bool)
        else:
            act, _ = model.predict(vn.normalize_obs(obs), deterministic=True)
        obs, _, term, trunc, info = env.step(act)
        xy.append(env.last_bar_xy.copy())
        if term or trunc:
            break
    xy = np.array(xy)
    gx, gy = env.lane.env.goal_center
    d = float(np.hypot(xy[-1, 0] - gx, xy[-1, 1] - gy))
    ok = info["outcome"] not in FAILURES and d <= 0.25
    line, = ax.plot(xy[:, 0], xy[:, 1], lw=1.5,
                    label=f"ep{i}: {info['outcome']}, {len(xy) - 1} steps, end {d:.2f} m"
                          f"{' OK' if ok else ''}")
    c = line.get_color()
    ax.plot(*xy[0], "o", color=c)
    ax.plot(*xy[-1], "x", color=c, ms=9)
    ax.add_patch(plt.Circle((gx, gy), 0.25, fill=False, color=c, ls="--"))
ax.add_patch(plt.Rectangle((0, -0.9), 3.5, 1.8, fill=False, color="gray", lw=0.8))
ax.set_xlim(-0.45, 4.45)
ax.set_ylim(-2.35, 2.35)
ax.set_aspect("equal")
ax.set_title(f"{a.model.split('/')[-1]} mode={a.mode} (o start, x end, dashed = 25 cm goal)")
ax.legend(fontsize=7, loc="lower right")
fig.savefig(a.out, dpi=110, bbox_inches="tight")
print("wrote", a.out)
