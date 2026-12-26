"""Who touches the obstacle in collision episodes: own base, partner base or the bar.

The last replay frame's events are often empty, so the body is found by geometry: the body
(own base footprint, partner base footprint, bar segment) closest to any wall or obstacle at the
last frame. Also reports the hit's position relative to the motion: whether the hitting base was
the front (leading in the bar's direction of travel) or the back of the pair.

usage: who_hit.py TRACE_DIR SUBJECT...   (TRACE_DIR from trace.py run)
"""

import glob
import json
import sys
from collections import Counter

import numpy as np

from who_leads.envs.tidycarry.params import Params
from who_leads.envs.tidycarry.scene import Scene, _shape_distance

P = Params()


def base_points(x, y, yaw):
    u = np.linspace(-P.base_length / 2, P.base_length / 2, 7)
    v = np.linspace(-P.base_width / 2, P.base_width / 2, 7)
    uu, vv = np.meshgrid(u, v)
    pts = (uu + 1j * vv).ravel() * np.exp(1j * yaw)
    return x + 1j * y + pts


def bar_points(pos, quat):
    w, _, _, z = quat
    yaw = 2 * np.arctan2(z, w)
    s = np.linspace(-P.bar_length / 2, P.bar_length / 2, 19)
    return pos[0] + 1j * pos[1] + s * np.exp(1j * yaw)


def main():
    d = sys.argv[1]
    eps_all = json.load(open(f"{d}/episodes.json"))
    for subj in sys.argv[2:]:
        eps = {m["k"]: m for m in eps_all if m["subject"] == subj}
        c, front = Counter(), Counter()
        for i, f in enumerate(sorted(glob.glob(f"{d}/{subj}/*.replay.json"))):
            r = json.load(open(f))
            if r["outcome"] != "collision":
                continue
            seat = eps[i]["seat"]
            scene = Scene.from_json(r["scene"])
            shapes = scene.all_walls() + scene.obstacles
            fr = r["frames"][-1]
            dist = {}
            for who, k in (("own", seat), ("partner", 1 - seat)):
                rb = fr["robots"][k]
                dist[who] = _shape_distance(base_points(rb["x"], rb["y"], rb["yaw"]), shapes).min()
            dist["bar"] = _shape_distance(
                bar_points(fr["bar"]["pos"], fr["bar"]["quat"]), shapes
            ).min()
            who = min(dist, key=dist.get)
            c[who] += 1
            if who != "bar":
                # front/back: compare the hitting base with the pair's motion over the last second
                f0 = r["frames"][max(0, len(r["frames"]) - 26)]
                v = np.array(fr["bar"]["pos"][:2]) - np.array(f0["bar"]["pos"][:2])
                k = seat if who == "own" else 1 - seat
                rel = np.array([fr["robots"][k]["x"], fr["robots"][k]["y"]]) - np.array(
                    fr["bar"]["pos"][:2]
                )
                front[f"{who}-{'front' if rel @ v > 0 else 'back'}"] += 1
        print(subj, "n_collision", sum(c.values()), dict(c), dict(front))


if __name__ == "__main__":
    main()
