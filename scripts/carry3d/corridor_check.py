"""Corridor scene sanity check (no learning): is every drawn task possible, and does it force a turn?

For N training-style scenes (src/cocarry/corridor.py), single process:
  1. geometry: post inside the corridor and near its middle, start/goal in opposite end zones, the start
     pose clear of walls and post at any Bar angle, BLOCKED (start-goal line through the post);
     free path per side of the post (grid flood fill) for the Bar centre of a lengthwise pair
     (disk 0.14 m + 0.05 margin: must exist on BOTH sides) and of a broadside pair (disk 0.68 m - 0.05:
     must be blocked on BOTH sides); counts by travel direction and post offset side;
  2. physics, first --physics scenes: (a) built through sb3_pair.PairEnv(task="corridor"), held still for
     5 decisions: no contact or outcome; (b) the start pose pushed straight at the goal (broadside): must
     end in a collision before the Bar centre gets past the post; (c) a lengthwise pair (Bar along the
     corridor) driven straight through the middle of each side gap, holding its line: must get 1 m past
     the post with no collision, detach or drop; plus --yaw-full scenes through PairEnv(start_yaw_full)
     held still (start angle anywhere in [-90, 90) degrees);
  3. plots 16 scenes.

usage: PYTHONPATH=src python scripts/carry3d/corridor_check.py OUT_DIR [--n 1000] [--physics 200] [--yaw-full 100]
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, "scripts/carry3d")
from sb3_pair import PairEnv  # noqa: E402

from cocarry import corridor as cor  # noqa: E402
from cocarry import onepost as op  # noqa: E402
from cocarry.doorway import HiddenGoalDoorway  # noqa: E402
from cocarry.env import GRASP_OFFSET, MOVER_RADIUS  # noqa: E402

GRID = 0.025
(X0, X1), (Y0, Y1) = cor.CORRIDOR_ARENA
xs = np.arange(X0 + GRID / 2, X1, GRID)
ys = np.arange(Y0 + GRID / 2, Y1, GRID)
XX, YY = np.meshgrid(xs, ys, indexing="ij")
REACH = GRASP_OFFSET + MOVER_RADIUS  # 0.68


def reachable(free, start_idx):
    seen = np.zeros_like(free)
    seen[start_idx] = free[start_idx]
    while True:
        grow = seen.copy()
        grow[1:] |= seen[:-1]
        grow[:-1] |= seen[1:]
        grow[:, 1:] |= seen[:, :-1]
        grow[:, :-1] |= seen[:, 1:]
        grow &= free
        if (grow == seen).all():
            return seen
        seen = grow


def idx(p):
    return (int((p[0] - X0) / GRID), int((p[1] - Y0) / GRID))


def path_sides(sc, disk):
    """{'north'/'south': bool} free path for a disk of radius `disk` from start to goal passing that side of
    the post. The disk only needs to fit at the start/goal for the test to mean anything: if the start or goal
    cell itself is not free the answer is False."""
    post = np.asarray(sc.post)
    free = ((XX - X0 >= disk) & (X1 - XX >= disk) & (YY - Y0 >= disk) & (Y1 - YY >= disk)
            & (np.hypot(XX - post[0], YY - post[1]) > sc.radius + disk))
    out = {}
    for side, cut in (("north", -1.0), ("south", 1.0)):
        # barrier from the post centre to the wall on the other side
        f = free & ~((cut * (YY - post[1]) >= 0) & (np.abs(XX - post[0]) <= GRID * 1.2))
        out[side] = bool(reachable(f, idx(sc.start))[idx(sc.goal)])
    return out


def movers_at(c, yaw):
    along = np.array([-np.sin(yaw), np.cos(yaw)])
    return np.asarray(c, float) + np.outer([-GRASP_OFFSET, GRASP_OFFSET], along)


def drive(sc, bar_pose, vx, y_target=None, past=1.0, max_decisions=1500, seed=0):
    """Drive both Movers at x speed command vx (arena axes); with y_target, each Mover steers its own y to it.
    Ends at an outcome or once the Bar centre is `past` m beyond the post along the travel direction.
    Returns (outcome or None, Bar centre got past the post, post geom in contact at the end)."""
    env = HiddenGoalDoorway(post_radius=sc.radius, arena_bounds=cor.CORRIDOR_ARENA)
    env.reset(seed, doorway_width=op.PARKED_DOORWAY_WIDTH, bar_pose=bar_pose, goal_x=float(sc.goal[0]),
              goal_y=float(sc.goal[1]), info_mode="both", post_center=sc.post, post_size=float(sc.radius))
    ce = env.env
    post_gid = ce._obstacle_geom_ids[2]
    sign = np.sign(vx)
    out, got_past = None, False
    for _ in range(max_decisions):
        poses = ce.telemetry().mover_poses
        world = np.zeros((2, 2))
        world[:, 0] = vx
        if y_target is not None:
            world[:, 1] = np.clip(4.0 * (y_target - poses[:, 1]), -0.5, 0.5)
        act = np.zeros((2, 3))  # actions are each Mover's own-frame twist: rotate the arena-axes command
        c, s_ = np.cos(poses[:, 2]), np.sin(poses[:, 2])
        act[:, 0] = c * world[:, 0] + s_ * world[:, 1]
        act[:, 1] = -s_ * world[:, 0] + c * world[:, 1]
        _, out, info = env.step(act)
        bx = float(info.bar_pose[0])
        got_past |= sign * (bx - sc.post[0]) > 0
        if out is not None or sign * (bx - sc.post[0]) >= past:
            break
    post_contact = any(post_gid in pair for pair in ce._contacts)
    return out, bool(got_past), post_contact


def main():
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--n", type=int, default=1000)
    p.add_argument("--physics", type=int, default=200)
    p.add_argument("--yaw-full", type=int, default=100)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(np.random.SeedSequence([31338]))
    scenes = [cor.sample_scene(rng) for _ in range(a.n)]
    stats, bad = Counter(), []
    gaps, trips = [], []
    for i, sc in enumerate(scenes):
        s, g, post, r = np.asarray(sc.start), np.asarray(sc.goal), np.asarray(sc.post), sc.radius
        stats[sc.direction] += 1
        stats["post_" + sc.offset_side] += 1
        stats[f"{sc.direction}_post_{sc.offset_side}"] += 1
        gn, gs = sc.gaps
        gaps += [gn, gs]
        trips.append(sc.trip)
        if not (min(gn, gs) > 0 and X0 < post[0] - r and post[0] + r < X1):
            bad.append((i, "post not inside the corridor"))
        if not (cor.POST_X[0] <= post[0] <= cor.POST_X[1] and abs(post[1] - cor.CENTER_Y) <= cor.POST_OFFSET):
            bad.append((i, "post off its zone"))
        if not cor.POST_RADIUS[0] <= r <= cor.POST_RADIUS[1]:
            bad.append((i, "radius out of range"))
        w, e = (s, g) if sc.direction == "east" else (g, s)
        if not (cor.WEST_ZONE[0] <= w[0] <= cor.WEST_ZONE[1] and cor.EAST_ZONE[0] <= e[0] <= cor.EAST_ZONE[1]
                and max(abs(s[1]), abs(g[1])) <= cor.SG_Y):
            bad.append((i, "start/goal off their end zones"))
        # start/goal body clear at ANY Bar angle: the whole turned-pair disk inside the walls, off the post
        for name, c in (("start", s), ("goal", g)):
            if min(c[0] - X0, X1 - c[0], c[1] - Y0, Y1 - c[1]) < REACH + 0.05:
                bad.append((i, f"{name} turned disk within 5 cm of a wall"))
            if np.linalg.norm(post - c) - r < REACH + op.POST_SG_MARGIN:
                bad.append((i, f"post within reach of {name}"))
        along, lat = op.line_frame(sc, post[None])
        if not (0 < along[0] < sc.trip and abs(lat[0]) <= r + 1e-9):
            bad.append((i, "not BLOCKED (line misses the post)"))
        lw = path_sides(sc, cor.LENGTHWISE_WIDTH / 2 + 0.05)
        bs = path_sides(sc, cor.BROADSIDE_WIDTH / 2 - 0.05)
        for side in ("north", "south"):
            stats[f"lengthwise_path_{side}"] += lw[side]
            stats[f"broadside_path_{side}"] += bs[side]
        if not all(lw.values()):
            bad.append((i, f"lengthwise path missing {lw}"))
        if any(bs.values()):
            bad.append((i, f"broadside path open {bs}"))
    phys = Counter()
    for i, sc in enumerate(scenes[: a.physics]):
        # (a) the real task wiring: PairEnv builds the scene; hold still
        env = PairEnv(1000 + i, 4.8, 0.25, 1.0, info_mode="both", task="corridor", start_goal=sc.as_tuple())
        obs, _ = env.reset()
        ce = env.lane.env.env
        gid = ce._obstacle_geom_ids[2]
        phys["post_size_in_physics"] += int(abs(ce._model.geom_size[gid, 0] - sc.radius) < 1e-9)
        phys["post_size_in_obs"] += int(abs(obs[0].reshape(4, 120)[-1, 70] * 5 - sc.radius) < 1e-5)
        phys["arena_is_corridor"] += int(ce.arena_bounds == cor.CORRIDOR_ARENA)
        for _ in range(5):
            _, _, term, trunc, info = env.step(np.zeros((2, 3)))
            if term or trunc or ce._contacts:
                bad.append((i, f"start outcome {info.get('outcome')} contacts {len(ce._contacts)}"))
                break
        else:
            phys["still_start_clean"] += 1
        yaw0 = float(ce.telemetry().bar_pose[2])
        vx = 1.0 if sc.direction == "east" else -1.0
        # (b) broadside straight at the goal
        out, past, post_contact = drive(sc, (*sc.start, yaw0), vx, seed=i)
        phys["broadside_" + str(out)] += 1
        phys["broadside_post_contact"] += int(post_contact)
        if out != "collision" or past:
            bad.append((i, f"broadside push: outcome {out}, got past {past}"))
        # (c) lengthwise through each gap's middle
        gn, gs = sc.gaps
        for side, yt in (("north", Y1 - gn / 2), ("south", Y0 + gs / 2)):
            out, past, _ = drive(sc, (sc.start[0], yt, np.pi / 2), 0.8 * vx, y_target=yt, seed=i)
            phys[f"lengthwise_{side}_{out}"] += 1
            if out is not None or not past:
                bad.append((i, f"lengthwise {side}: outcome {out}, got past {past}"))
        phys["physics_checked"] += 1
    for j in range(a.yaw_full):  # training-style draws with the full start-angle range
        env = PairEnv(50_000 + j, 4.8, 0.25, 1.0, info_mode="both", task="corridor", start_yaw_full=True)
        env.reset()
        ce = env.lane.env.env
        phys["yawfull_abs_deg_max"] = max(phys["yawfull_abs_deg_max"], round(abs(np.rad2deg(env.scene_yaw))))
        for _ in range(5):
            _, _, term, trunc, info = env.step(np.zeros((2, 3)))
            if term or trunc or ce._contacts:
                bad.append((f"yawfull {j}", f"start outcome {info.get('outcome')} contacts {len(ce._contacts)}"))
                break
        else:
            phys["yawfull_still_clean"] += 1
    summary = {
        "n": a.n, "n_bad": len(bad), "bad": bad[:30], **stats, "physics": dict(phys),
        "gap_m": [round(min(gaps), 3), round(float(np.mean(gaps)), 3), round(max(gaps), 3)],
        "trip_m": [round(min(trips), 2), round(float(np.mean(trips)), 2), round(max(trips), 2)],
        "radius_m": [round(min(sc.radius for sc in scenes), 3), round(max(sc.radius for sc in scenes), 3)],
        "post_offset_m": [round(min(sc.post[1] for sc in scenes), 3), round(max(sc.post[1] for sc in scenes), 3)],
        "sizes": {"width": cor.CORRIDOR_WIDTH, "arena": cor.CORRIDOR_ARENA, "post_x": cor.POST_X,
                  "post_offset": cor.POST_OFFSET, "west_zone": cor.WEST_ZONE, "east_zone": cor.EAST_ZONE,
                  "sg_y": cor.SG_Y, "lengthwise_width": cor.LENGTHWISE_WIDTH,
                  "broadside_width": cor.BROADSIDE_WIDTH},
    }
    print(json.dumps(summary, indent=1))
    (a.out / "check.json").write_text(json.dumps(summary, indent=1) + "\n")
    pick = scenes[:16]
    fig, axes = plt.subplots(8, 2, figsize=(16, 19))
    for ax, sc in zip(axes.ravel(), pick):
        ax.add_patch(plt.Rectangle((X0, Y0), X1 - X0, Y1 - Y0, fill=False, lw=2))
        for zx in (cor.WEST_ZONE, cor.EAST_ZONE):
            ax.add_patch(plt.Rectangle((zx[0], -cor.SG_Y), zx[1] - zx[0], 2 * cor.SG_Y, fill=False, ls=":",
                                       color="gray"))
        ax.axhline(cor.CENTER_Y, color="gray", lw=0.5, ls="--")
        ax.add_patch(plt.Circle(sc.post, sc.radius, color="k"))
        ax.add_patch(plt.Circle(sc.goal, 0.25, fill=False, color="g", ls="--"))
        m = movers_at(sc.start, 0.0)
        ax.plot(m[:, 0], m[:, 1], "b-", lw=3)
        for q in m:
            ax.add_patch(plt.Circle(q, MOVER_RADIUS, fill=False, color="b"))
        ax.annotate("", xy=sc.goal, xytext=sc.start, arrowprops=dict(arrowstyle="->", color="gray", lw=0.8))
        ax.plot(*sc.goal, "g*", ms=10)
        gn, gs = sc.gaps
        ax.text(sc.post[0] + 0.5, Y1 - 0.15, f"N gap {gn:.2f}", fontsize=8)
        ax.text(sc.post[0] + 0.5, Y0 + 0.05, f"S gap {gs:.2f}", fontsize=8)
        ax.set_title(f"{sc.direction}-bound, post {sc.offset_side} {sc.post[1]:+.3f} m, r {sc.radius:.2f}, "
                     f"trip {sc.trip:.1f} m", fontsize=9)
        ax.set_xlim(X0 - 0.1, X1 + 0.1)
        ax.set_ylim(Y0 - 0.1, Y1 + 0.1)
        ax.set_aspect("equal")
        ax.set_xticks(range(int(X0), int(X1) + 1))
        ax.set_yticks([Y0, 0, Y1])
    fig.suptitle(f"Corridor {X1 - X0:.0f} x {cor.CORRIDOR_WIDTH} m: blue = start Bar and Movers (broadside), "
                 "green star / dashed = goal (25 cm), black = post, dotted = end zones\n"
                 f"a lengthwise pair is {cor.LENGTHWISE_WIDTH:.2f} m wide, a broadside pair "
                 f"{cor.BROADSIDE_WIDTH:.2f} m", fontsize=11)
    fig.savefig(a.out / "scenes.png", dpi=80, bbox_inches="tight")


if __name__ == "__main__":
    main()
