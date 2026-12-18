"""Replays: one JSON file per episode (format in docs/unified-env-spec.md, "Replay JSON"), and a
2D top-down plot drawn from it. The 3D views are meant to read the same file.

    env = TidyCarryEnv("T4", record=True)
    obs, info = env.reset(seed=7)
    ... step until the episode ends ...
    save_replay(env, "ep.json", agents=["lucas/run_a", "ryan/run_b"])
    plot_replay("ep.json", "ep.png")

Frames are taken every physics step (20 ms, 50 Hz), plus the reset frame at t = 0. An episode that
ends inside a physics step gets its last frame at the end time. agents[0] holds the bar's minus
end (robot 0), agents[1] the plus end. Wrenches are what each wrist puts on the bar, world axes.
"""

from __future__ import annotations

import json
import math
import subprocess
from pathlib import Path

from who_leads.envs.tidycarry.params import Params
from who_leads.envs.tidycarry.scene import Scene


def current_commit() -> str:
    try:
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True,
                             text=True, cwd=Path(__file__).parent, timeout=5)
        return out.stdout.strip() or "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def make_replay(env, agents=("agent0", "agent1"), commit: str | None = None) -> dict:
    """Build the replay dict from an env created with record=True."""
    if not env.record:
        raise ValueError("create the env with record=True to keep frames")
    return {
        "commit": commit or current_commit(),
        "scene": env.scene.to_json(),
        "agents": list(agents),
        "dt": env.params.physics_dt,
        "frames": env.frames,
        "outcome": env.outcome,
        "summary": {"time_s": round(env.time, 6), "touch_count": env.touch_count,
                    "collision_count": env.collision_count,
                    "contact_time_s": round(env.contact_time, 6)},
    }


def save_replay(env, path, agents=("agent0", "agent1"), commit: str | None = None) -> dict:
    replay = make_replay(env, agents, commit)
    Path(path).write_text(json.dumps(replay))
    return replay


def load_replay(path) -> dict:
    return json.loads(Path(path).read_text())


def plot_replay(path, out_png, every: int = 25) -> None:
    """Top-down plot: walls, obstacles, bar centre path, the bar every `every` frames (0.5 s),
    both bases at start and end, start and goal, outcome. Needs matplotlib."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle, Polygon, Rectangle

    replay = load_replay(path) if not isinstance(path, dict) else path
    scene = Scene.from_json(replay["scene"])
    frames = replay["frames"]
    w, h = scene.arena
    fig, ax = plt.subplots(figsize=(8, 8 * h / w + 0.6))
    ax.add_patch(Rectangle((0, 0), w, h, fill=False, lw=2, ec="k"))

    def draw(shape, color):
        if shape.type == "cylinder":
            ax.add_patch(Circle(shape.center, shape.radius, color=color))
        else:
            ax.add_patch(Polygon(_box(shape.center, shape.half, shape.yaw), color=color))

    for s in scene.walls:
        draw(s, "0.35")
    for s in scene.obstacles:
        draw(s, "0.6")
    ax.add_patch(Circle(scene.goal, 0.25, fill=False, ec="green", lw=2))
    ax.plot(*scene.goal, "g+", ms=12)
    xs = [f["bar"]["pos"][0] for f in frames]
    ys = [f["bar"]["pos"][1] for f in frames]
    ax.plot(xs, ys, "-", color="tab:red", lw=1.5, label="bar centre")
    p = Params()  # sizes for drawing only
    half_bar = p.bar_length / 2
    half_base = (p.base_length / 2, p.base_width / 2)
    for f in frames[::every] + frames[-1:]:
        yaw = _quat_yaw(f["bar"]["quat"])
        (x, y), d = f["bar"]["pos"][:2], (half_bar * math.cos(yaw), half_bar * math.sin(yaw))
        ax.plot([x - d[0], x + d[0]], [y - d[1], y + d[1]], color="tab:red", alpha=0.35, lw=2)
    colors = ("tab:blue", "tab:orange")
    for f, alpha in ((frames[0], 0.35), (frames[-1], 0.9)):
        for i, r in enumerate(f["robots"]):
            ax.add_patch(Polygon(_box((r["x"], r["y"]), half_base, r["yaw"]), color=colors[i],
                                 alpha=alpha))
    events = [_event_label(e) for f in frames for e in f["events"]]
    title = f"{scene.task} seed {scene.seed}: {replay['outcome']}, {frames[-1]['t']:.1f} s"
    if events:
        title += f"\n{', '.join(dict.fromkeys(events))}"
    ax.set_title(title, fontsize=9)
    ax.set_xlim(-0.3, w + 0.3)
    ax.set_ylim(-0.3, h + 0.3)
    ax.set_aspect("equal")
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig(out_png, dpi=110)
    plt.close(fig)


def _box(center, half, yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    return [(center[0] + c * x - s * y, center[1] + s * x + c * y)
            for x, y in ((half[0], half[1]), (-half[0], half[1]), (-half[0], -half[1]),
                         (half[0], -half[1]))]


def _quat_yaw(q) -> float:
    w, x, y, z = q
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def _event_label(e) -> str:
    """Short text for a replay event (dicts since spec v3; older replays hold strings)."""
    if isinstance(e, str):
        return e
    return ":".join(str(e[k]) for k in ("type", "body", "with", "reason") if k in e)
