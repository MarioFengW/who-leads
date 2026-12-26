"""Headless core for the 3D TidyCarry interactive keyboard demo (PLAN Dec 21 17:10, D5 physics).

A human controls one TidyBot with 8-direction WASD / arrow keys (plus optional Q/E bar turn and
Space ramped brake), while a trained RoleCarry policy (or baseline script) holds the other end.
No GUI toolkit imports here so it runs cleanly on headless servers (`--selftest`) and laptops.

D5 keyboard physics (calibrated on Scorecard v3 Calibration 2):
- Released keys: lazy compliant follower (c = 0.90), wish = 0 -> policy can lead smoothly without
  tearing the 22 N wrist.
- Pressed keys: firm authority (c = 0.15) with smooth ramp at 0.25 m/s^2 (Driver.ACCEL) initialized
  from current bar velocity (`vinit`) on press onset so human takeovers are bumpless.
- Space (brake): smooth deceleration toward 0 at 0.25 m/s^2 (c = 0.20).
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from who_leads.envs.tidycarry import Params, TidyCarryEnv
from who_leads.envs.tidycarry.obs import RobotView, robot_view
from who_leads.envs.tidycarry.replay import make_replay
from who_leads.envs.tidycarry.scene import Scene, Shape, scene_from_seed
from who_leads.rolecarry.agents import ComplianceAgent, RouteAgent
from who_leads.rolecarry.bank import RouteCache
from who_leads.rolecarry.driver import Driver
from who_leads.rolecarry.policy import RoleCarryAgent

# Non-test preset seeds (far below TEST_SEED_BASE = 1e9; never touches sealed key 0 or spent keys)
PRESET_SEEDS: tuple[tuple[str, int], ...] = (
    ("T1", 1001),
    ("T1", 1002),
    ("T1", 1003),
    ("T4", 1001),
    ("T4", 1002),
    ("T4", 1003),
    ("T8", 1001),
    ("T8", 1002),
    ("T8", 1003),
)

DEFAULT_POLICIES: tuple[tuple[str, str], ...] = (
    ("P5H_s79 (final policy)", "results/rolecarry/checkpoints/P5H_s79/final.pt"),
    ("P3S_s72 (Phase-3 smooth)", "results/rolecarry/checkpoints/P3S_s72/final.pt"),
    ("P3S_s73 (Phase-3 smooth)", "results/rolecarry/checkpoints/P3S_s73/final.pt"),
    ("S2IB_s52 (Stage-2 winner)", "results/rolecarry/checkpoints/S2IB_s52/final.pt"),
    ("S2IB_s67 (Stage-2 winner)", "results/rolecarry/checkpoints/S2IB_s67/final.pt"),
    ("S2GB_s65 (runner-up)", "results/rolecarry/checkpoints/S2GB_s65/final.pt"),
    ("comply (always follows)", "comply"),
    ("geo (always leads)", "geo"),
)


@dataclass
class KeyInput:
    """Instantaneous keyboard state from the UI (world xy in [-1, 1] or brake/turn)."""

    dx: float = 0.0
    dy: float = 0.0
    turn: float = 0.0  # -1 (CW) .. +1 (CCW)
    brake: bool = False

    @property
    def active(self) -> bool:
        return self.brake or abs(self.dx) > 1e-6 or abs(self.dy) > 1e-6 or abs(self.turn) > 1e-6


class KeyboardDriver:
    """Turns discrete 8-direction keyboard inputs into bumpless TidyCarry velocity actions."""

    def __init__(
        self,
        params: Params | None = None,
        *,
        accel: float = 0.25,
        c_released: float = 0.90,
        c_pressed: float = 0.15,
        c_brake: float = 0.20,
        speed_scale: float = 0.95,
    ):
        self.params = params or Params()
        self.driver = Driver(self.params)
        self.driver.dv = accel * self.params.decision_dt / self.params.max_speed
        self.c_released = c_released
        self.c_pressed = c_pressed
        self.c_brake = c_brake
        self.speed_scale = speed_scale
        self._was_active = False

    def reset(self) -> None:
        self.driver.reset()
        self._was_active = False

    def act(self, view: RobotView, keys: KeyInput) -> np.ndarray:
        bv, bw = self.driver.bar_motion(view)
        if keys.active != self._was_active:
            # Bumpless onset / release: initialize smoothed intent from current bar motion
            self.driver.v = bv.copy()
            self.driver.turn = bw
            self._was_active = keys.active

        if keys.brake:
            wish_v = np.zeros(2)
            wish_turn = 0.0
            c = self.c_brake
        elif keys.active:
            vec = np.array([keys.dx, keys.dy], float)
            n = float(np.hypot(*vec))
            wish_v = (vec / n) * self.speed_scale if n > 1e-6 else bv
            wish_turn = float(np.clip(keys.turn, -1.0, 1.0)) * 0.4
            c = self.c_pressed
        else:
            wish_v = np.zeros(2)
            wish_turn = 0.0
            c = self.c_released

        return self.driver.step(view, wish_v, wish_turn, c)


@dataclass
class StepTelemetry:
    time: float
    outcome: str | None
    bar_xy: tuple[float, float]
    bar_yaw: float
    bar_speed: float
    dist_goal: float
    time_in_goal: float
    f_human: float
    f_ai: float
    role_hat: float | None
    human_active: bool
    human_cmd: tuple[float, float]
    ai_cmd: tuple[float, float]
    robots_xy: tuple[tuple[float, float], tuple[float, float]]
    robots_yaw: tuple[float, float]
    step_ms: float


def load_preset_scene(task: str, seed: int, params: Params | None = None) -> Scene:
    return scene_from_seed(task, seed, params or Params(), layout="eval")


def with_obstacles(scene: Scene, obstacles: list[Shape]) -> Scene:
    return Scene(
        task=scene.task,
        seed=None,
        arena=scene.arena,
        walls=scene.walls,
        obstacles=tuple(obstacles),
        start_center=scene.start_center,
        start_yaw=scene.start_yaw,
        goal=scene.goal,
        time_limit_s=scene.time_limit_s,
        meta=scene.meta,
    )


def validate_scene(scene: Scene, params: Params | None = None) -> tuple[bool, str, int]:
    """Check if a custom scene has a valid carrying route and count left/right decisions."""
    p = params or Params()
    try:
        routes = RouteCache(p).get(scene)
    except Exception as exc:
        return False, f"Invalid layout: {exc}", 0
    if not math.isfinite(routes.start_cost) or routes.start_cost <= 0:
        return False, "No valid route from start to goal.", 0
    return (
        True,
        f"Valid route ({routes.start_cost:.1f} m, {routes.n_decisions} decisions)",
        routes.n_decisions,
    )


def load_partner(spec: str, repo_root: Path, params: Params, cache: RouteCache):
    if spec == "comply":
        return ComplianceAgent(params)
    if spec == "geo":
        return RouteAgent(params, cache=cache)
    p = Path(spec)
    if not p.is_absolute():
        p = repo_root / p
    return RoleCarryAgent.load(str(p), deterministic=True)


def available_policies(repo_root: Path) -> list[tuple[str, str]]:
    out = []
    for label, spec in DEFAULT_POLICIES:
        if spec in ("comply", "geo"):
            out.append((label, spec))
        else:
            p = Path(spec) if Path(spec).is_absolute() else (repo_root / spec)
            if p.exists():
                out.append((label, str(p)))
    return out


class Demo3DSession:
    """Stateful 3D carry session between a human (KeyboardDriver) and an AI partner."""

    def __init__(
        self,
        repo_root: Path,
        *,
        policy_spec: str | None = None,
        human_seat: int = 0,
        scene: Scene | None = None,
        time_limit_s: float = 90.0,
    ):
        self.repo_root = Path(repo_root)
        self.params = Params()
        self.cache = RouteCache(self.params)
        self.human_seat = human_seat
        self.time_limit_s = time_limit_s
        self.policies = available_policies(self.repo_root)
        self.policy_idx = 0
        if policy_spec is not None:
            self.policy_label = (
                Path(policy_spec).parent.name if policy_spec.endswith(".pt") else policy_spec
            )
            self.policy_spec = policy_spec
        else:
            self.policy_label, self.policy_spec = self.policies[0]
        self.ai = load_partner(self.policy_spec, self.repo_root, self.params, self.cache)
        self.kb = KeyboardDriver(self.params)
        self.scene = scene or load_preset_scene(*PRESET_SEEDS[0], self.params)
        self.env = TidyCarryEnv(self.scene.task, self.params, record=True)
        self.raw: dict = {}
        self.last_tel: StepTelemetry | None = None
        self.done = False
        self.reset(self.scene)

    def set_policy(self, idx: int) -> None:
        self.policy_idx = idx % len(self.policies)
        self.policy_label, self.policy_spec = self.policies[self.policy_idx]
        self.ai = load_partner(self.policy_spec, self.repo_root, self.params, self.cache)
        self.reset(self.scene)

    def swap_seat(self) -> None:
        self.human_seat = 1 - self.human_seat
        self.reset(self.scene)

    def reset(self, scene: Scene | None = None) -> StepTelemetry:
        if scene is not None:
            self.scene = Scene(
                task=scene.task,
                seed=scene.seed,
                arena=scene.arena,
                walls=scene.walls,
                obstacles=scene.obstacles,
                start_center=scene.start_center,
                start_yaw=scene.start_yaw,
                goal=scene.goal,
                time_limit_s=self.time_limit_s,
                meta=scene.meta,
            )
        self.env = TidyCarryEnv(self.scene.task, self.params, record=True)
        self.env.reset(scene=self.scene)
        self.raw = self.env.raw_state()
        self.kb.reset()
        self.ai.reset(self.scene)
        self.done = False
        self.last_tel = self._make_tel(None, np.zeros(2), np.zeros(2), False, None, 0.0, 0.0, 0.0)
        return self.last_tel

    def _world_cmd(self, view: RobotView, a: np.ndarray) -> np.ndarray:
        x = np.asarray(view.bar_mat[:2, 0], float)
        x /= max(float(np.hypot(*x)), 1e-9)
        y = np.array((-x[1], x[0]))
        return float(a[0]) * x + float(a[1]) * y

    def _make_tel(
        self,
        outcome: str | None,
        hc: np.ndarray,
        ac: np.ndarray,
        human_active: bool,
        role_hat: float | None,
        t: float,
        tig: float,
        step_ms: float,
    ) -> StepTelemetry:
        raw = self.raw
        hs, ais = self.human_seat, 1 - self.human_seat
        bar = np.asarray(raw["bar_pos"][:2], float)
        bv = np.asarray(raw["bar_vel"][:2], float)
        rp = np.asarray(raw["robot_pose"], float)
        r0, r1 = rp[0, :2], rp[1, :2]
        y0, y1 = float(rp[0, 2]), float(rp[1, 2])
        w = np.asarray(raw["wrench"], float)
        fh = float(np.linalg.norm(w[hs, :3]))
        fa = float(np.linalg.norm(w[ais, :3]))
        bx = np.asarray(raw["bar_mat"][:2, 0], float)
        byaw = math.atan2(float(bx[1]), float(bx[0]))
        return StepTelemetry(
            time=t,
            outcome=outcome,
            bar_xy=(float(bar[0]), float(bar[1])),
            bar_yaw=byaw,
            bar_speed=float(np.hypot(*bv)),
            dist_goal=float(math.dist(bar, self.scene.goal)),
            time_in_goal=tig,
            f_human=fh,
            f_ai=fa,
            role_hat=role_hat,
            human_active=human_active,
            human_cmd=(float(hc[0]), float(hc[1])),
            ai_cmd=(float(ac[0]), float(ac[1])),
            robots_xy=((float(r0[0]), float(r0[1])), (float(r1[0]), float(r1[1]))),
            robots_yaw=(y0, y1),
            step_ms=step_ms,
        )

    def step(self, keys: KeyInput) -> StepTelemetry:
        if self.done:
            assert self.last_tel is not None
            return self.last_tel
        t0 = time.perf_counter()
        hs, ais = self.human_seat, 1 - self.human_seat
        hv = robot_view(self.raw, hs)
        av = robot_view(self.raw, ais)
        a_h = self.kb.act(hv, keys)
        a_ai = self.ai.act(av)
        role_hat = None
        if hasattr(self.ai, "role"):
            rh = self.ai.role()
            if rh is not None and len(rh) > 0:
                role_hat = float(rh[0])
        hc = self._world_cmd(hv, a_h)
        ac = self._world_cmd(av, a_ai)
        actions = np.zeros((2, 3))
        actions[hs], actions[ais] = a_h, a_ai
        _, _, term, trunc, info = self.env.step(actions)
        self.raw = self.env.raw_state()
        self.done = bool(term or trunc)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        self.last_tel = self._make_tel(
            info["outcome"] if self.done else None,
            hc,
            ac,
            keys.active,
            role_hat,
            float(info["time"]),
            float(info.get("time_in_goal", 0.0)),
            dt_ms,
        )
        return self.last_tel

    def save_replay(self, out_dir: Path) -> Path:
        out_dir.mkdir(parents=True, exist_ok=True)
        names = (
            ("human", self.policy_label) if self.human_seat == 0 else (self.policy_label, "human")
        )
        rp = make_replay(self.env, names)
        ts = time.strftime("%Y%m%d_%H%M%S")
        path = out_dir / f"demo3d_{ts}_{self.scene.task}.replay.json"
        path.write_text(json.dumps(rp))
        return path
