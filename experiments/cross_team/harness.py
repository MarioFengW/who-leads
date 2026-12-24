"""Play Lucas x Ryan trips while controlling what each robot feels at its wrist."""

from __future__ import annotations

import sys
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for _p in (ROOT / "scripts" / "tidycarry", ROOT / "experiments" / "tidycarry_il", ROOT / "src"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import eval_lucas_ryan as base  # noqa: E402
from train_ppo import _obs, eval_scenes, run_params, task_of  # noqa: E402

from who_leads.envs.tidycarry.env import TidyCarryEnv  # noqa: E402
from who_leads.envs.tidycarry.obs import RobotView, observe_views, robot_view  # noqa: E402
from who_leads.envs.tidycarry.params import Params  # noqa: E402
from who_leads.metrics.symmetry import chosen_side  # noqa: E402

FRESH_KEY = 42
FORBIDDEN_KEYS = (0, 4, 7)
OPPOSE_WINDOW_S = 4.0
MIN_COMMAND = 0.05  # m/s; slower commands have no meaningful direction

for _s in ("P3S_s78", "P3S_s79", "S2IB_s66", "S2IB_s67"):
    base.RYAN_MODELS.setdefault(_s, base.RYAN_ROOT / _s / "final.pt")

# (scene index, decision, sensed wrench in the robot's own bar frame) -> what it feels instead
Feel = Callable[[int, int, np.ndarray], np.ndarray]


@dataclass(frozen=True)
class Trip:
    scene: int
    outcome: str
    time: float
    side: int | None
    peak_force: float
    oppose_share: float
    felt: np.ndarray  # (T, 2, 6) sensed wrench, own bar frames, before any replacement

    def row(self) -> dict:
        return {
            "scene": self.scene,
            "outcome": self.outcome,
            "success": self.outcome == "success",
            "time": self.time,
            "side": self.side,
            "peak_force": self.peak_force,
            "oppose_share": self.oppose_share,
        }


def to_bar(view: RobotView) -> np.ndarray:
    rot = view.bar_mat.T
    return np.concatenate((rot @ view.wrench[:3], rot @ view.wrench[3:]))


def with_bar_wrench(view: RobotView, w: np.ndarray) -> RobotView:
    rot = view.bar_mat
    return replace(view, wrench=np.concatenate((rot @ w[:3], rot @ w[3:])))


def constant(value: np.ndarray) -> Feel:
    return lambda scene, t, w: value


def replay(traces: list[np.ndarray], seat: int, shift: int) -> Feel:
    """Wrench recorded on scene + shift, repeated from its start if the trip lasts longer."""

    def feel(scene: int, t: int, w: np.ndarray) -> np.ndarray:
        rec = traces[(scene + shift) % len(traces)]
        return rec[t % len(rec), seat]

    return feel


def oppose_share(commands: list[np.ndarray], dt: float) -> float:
    """Share of the first seconds in which the two commanded velocities point apart (> 90 deg)."""
    cmd = np.asarray(commands[: max(1, round(OPPOSE_WINDOW_S / dt))])
    speed = np.linalg.norm(cmd, axis=2)
    moving = (speed > MIN_COMMAND).all(axis=1)
    return float((moving & ((cmd[:, 0] * cmd[:, 1]).sum(axis=1) < 0)).mean())


def play(
    spec0: str,
    spec1: str,
    task: str,
    n: int,
    feel: tuple[Feel | None, Feel | None] = (None, None),
    key: int = FRESH_KEY,
    scenes: list | None = None,
) -> list[Trip]:
    """n trips on the key's scenes, or on the given scenes (tests only)."""
    if key in FORBIDDEN_KEYS:
        raise ValueError(f"scene key {key} is reserved")
    holder: list = []
    seats = [base._SeatWrapper(s, holder) for s in (spec0, spec1)]
    cfg = seats[0].cfg or seats[1].cfg
    params = run_params(cfg, "spec") if cfg is not None else Params()
    env = TidyCarryEnv(task_of(task), params, record=False)
    holder.append(env)
    for s in seats:
        if s.kind == "ryan":
            s.impl.params = env.params
            s.impl.features.params = env.params
    rng = np.random.default_rng(1234)
    if scenes is None:
        scenes = eval_scenes(task, n, params, key=key)
    return [_trip(env, seats, feel, i, sc, rng) for i, sc in enumerate(scenes)]


def _sense(env, feel, scene: int, t: int) -> tuple[list[RobotView], np.ndarray, np.ndarray]:
    raw = env.raw_state()
    views = [robot_view(raw, i) for i in (0, 1)]
    real = np.stack([to_bar(v) for v in views])
    views = [
        v if f is None else with_bar_wrench(v, f(scene, t, real[i]))
        for i, (v, f) in enumerate(zip(views, feel, strict=True))
    ]
    return views, observe_views(views, env.obs_space, env.params), real


def _trip(env, seats, feel, index: int, scene, rng) -> Trip:
    env.reset(scene=scene)
    for i, s in enumerate(seats):
        s.reset(env, i, rng)
    felt, bar, commands, peak, t = [], [], [], 0.0, 0
    views, obs, real = _sense(env, feel, index, t)
    while True:
        felt.append(real)
        bar.append(env.raw_state()["bar_pos"][:2].copy())
        acts = [_act(env, s, i, views[i], obs) for i, s in enumerate(seats)]
        act = np.stack(acts).astype(np.float32)
        clipped = np.clip(act, -1.0, 1.0)
        commands.append(
            np.stack([_world(clipped[i], views[i].pose[2]) for i in (0, 1)]) * env.params.max_speed
        )
        _, _, term, trunc, info = env.step(act)
        t += 1
        peak = max(peak, float(np.linalg.norm(env.wrenches()[:, :3], axis=1).max()))
        views, obs, real = _sense(env, feel, index, t)
        for s in seats:
            s.push(obs, clipped)
        if term or trunc:
            break
    side = None
    if len(env.scene.obstacles) == 1:
        side = chosen_side(
            np.asarray(bar), env.scene.start_center, env.scene.goal, env.scene.obstacles[0].center
        )
    return Trip(
        index,
        str(info["outcome"]),
        round(float(env.time), 2),
        side,
        round(peak, 2),
        round(oppose_share(commands, env.params.decision_dt), 4),
        np.asarray(felt),
    )


def _act(env, seat, i: int, view: RobotView, obs: np.ndarray) -> np.ndarray:
    if seat.kind == "ryan":
        return np.asarray(seat.impl.act_view(view, arena_h=float(env.scene.arena[1])))
    return seat.act(env, _obs(env, obs))


def _world(action: np.ndarray, yaw: float) -> np.ndarray:
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array((c * action[0] - s * action[1], s * action[0] + c * action[1]))
