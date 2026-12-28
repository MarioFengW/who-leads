"""One interface for the five kinds of agent. Thin adapters: all loading, observations and scripts
are Lucas's (scripts/tidycarry/cross_eval.py) or Ryan's (src/who_leads/rolecarry) own code.

A seat is one agent at one end of the bar, called at every decision of the env (25 Hz):
    reset(env, end, trip)   after env.reset
    act(env, obs)           -> (vx, vy, turn); obs = the env's two observation rows + time left
    push(obs, actions)      after env.step (only Lucas's models with a memory use it)
"""

from __future__ import annotations

import functools
import math
import sys
from typing import NamedTuple

import numpy as np
from plan import MIRROR, MODELS, REPO, TASKS, check_files, model_path

sys.path.insert(0, str(REPO / "results/rolecarry/diag/V3_scorecard"))

import cross_eval  # noqa: E402  (Lucas: scripts/tidycarry)
import v3  # noqa: E402  (Ryan: the switching partners behind exam.py)

from who_leads.envs.tidycarry import Params  # noqa: E402
from who_leads.envs.tidycarry.obs import robot_view  # noqa: E402
from who_leads.rolecarry import evaluation  # noqa: E402
from who_leads.rolecarry.agents import ComplianceAgent, RouteAgent  # noqa: E402
from who_leads.rolecarry.bank import RouteCache  # noqa: E402
from who_leads.rolecarry.evaluation import RoleScenario, scenario  # noqa: E402
from who_leads.rolecarry.partners import LEADER, PASSIVE, TESTING  # noqa: E402
from who_leads.rolecarry.policy import RoleCarryAgent  # noqa: E402
from who_leads.rolecarry.routes import DecisionTracker  # noqa: E402

ROUTES = RouteCache()  # route maps (about a second each), shared by Ryan's scripts in a process


class Trip(NamedTuple):
    key: int
    scenes: list  # the task's scenes; this trip is scenes[i]
    i: int
    rng: np.random.Generator  # Lucas's scripts draw their personality from it


class LucasSeat:
    """His models (own observation, memory and normaliser; a new action every decision) and his
    scripts, both as cross_eval.py builds them."""

    def __init__(self, spec: str):
        self.seat = cross_eval.make_seat(spec)
        self.act, self.push = self.seat.act, self.seat.push

    def reset(self, env, end: int, trip: Trip) -> None:
        self.seat.reset(env, end, trip.rng)


class RyanSeat:
    """His policies and simple scripts. They read robot_view only; a policy builds its own 176
    numbers from it and holds each action for 3 decisions by itself."""

    def __init__(self, agent):
        self.agent = agent

    def reset(self, env, end: int, trip: Trip) -> None:
        self.end = end
        self.agent.reset(env.scene)

    def act(self, env, obs) -> np.ndarray:
        return self.agent.act(robot_view(env.raw_state(), self.end))

    def push(self, obs, actions) -> None:
        pass


LEAD_THEN_PASSIVE = RoleScenario(LEADER, TESTING, "strong", PASSIVE, None)
PASSIVE_THEN_LEAD = RoleScenario(PASSIVE, TESTING, None, LEADER, "strong")
ROLE_ROWS = {  # rows of exam.py -> (scenario, number of role changes), as in v3._job
    "follower": (scenario("follower"), 0),
    "detour_strong": (scenario("leader_strong"), 0),
    "leader>follower": (LEAD_THEN_PASSIVE, 1),
    "follower>leader": (PASSIVE_THEN_LEAD, 1),
    "F>L>F": (PASSIVE_THEN_LEAD, 2),
    "L>F>L": (LEAD_THEN_PASSIVE, 2),
}
FREE_ROWS = ("follower", "leader>follower")  # these insist on no side


def forced_sides(row: str, routes) -> dict[int, float] | None:
    """The side the partner insists on at each decision (-1 left, +1 right): the longer one, or the
    right one if both are equally long. None for FREE_ROWS."""
    if row in FREE_ROWS:
        return None
    cost = routes.dec_cost
    return {j: 1.0 if cost[j][0] <= cost[j][1] else -1.0 for j in range(routes.n_decisions)}


@functools.cache
def _patch_switches() -> None:
    v3._init()  # once per process: evaluation.EvalRolePartner becomes v3's switching partner


class RyanRoleSeat:
    """His partners with a role (EvalRolePartner). The set-up below repeats what v3._job and
    evaluation.run_episode do before their first step; the partner itself is his class."""

    def __init__(self, row: str):
        self.row = row
        self.role, self.switches = ROLE_ROWS[row]
        _patch_switches()

    def reset(self, env, end: int, trip: Trip) -> None:
        k, routes = TASKS.index(env.scene.task), ROUTES.get(env.scene)
        self.end, self.tracker = end, DecisionTracker(routes)
        self.tracker.update(env.raw_state()["bar_pos"])
        rng = np.random.default_rng([7 + 1000 * k + trip.i, 31])
        self.partner = evaluation.EvalRolePartner(rng, Params(), "train", leader_ctl="geo")
        self.partner.reset(routes, self.tracker, end)
        t_switch = math.inf if self.role.fam_b is None else rng.uniform(*self.role.t_switch)
        self._set_switches(trip, k)
        self.partner.setup(
            self.role.fam_a,
            self.role.route,
            self.role.style_a,
            self.role.fam_b,
            float(t_switch),
            self.role.style_b,
            forced_sides=forced_sides(self.row, routes),
        )

    def _set_switches(self, trip: Trip, k: int) -> None:
        """Where on the route the role changes (v3 reads its global _CFG in setup). The exam skips
        scenes without an obstacle to decide on, and counts only the others (`rank`)."""
        rank = trip.i
        if self.row != "leader>follower":
            rank = sum(ROUTES.get(s).n_decisions > 0 for s in trip.scenes[: trip.i])
        config = {"mode": "none", "smooth": False}
        if self.switches == 1:
            f1 = v3._stratified_sw1(trip.key, 7, k, rank)
            config = {"mode": "sw1", "smooth": True, "f1": f1}
        elif self.switches == 2:
            f1, f2 = v3._stratified_sw2(trip.key, 7, k, rank)
            config = {"mode": "sw2", "smooth": True, "f1": f1, "f2": f2}
        v3._CFG.clear()
        v3._CFG.update(config)

    def act(self, env, obs) -> np.ndarray:
        raw = env.raw_state()
        self.tracker.update(raw["bar_pos"])
        return self.partner.act(robot_view(raw, self.end))

    def push(self, obs, actions) -> None:
        pass


def make_seat(cfg: dict, entry: dict):
    """A new agent for one end. Two ends never share one: each keeps its own memory."""
    kind = entry["kind"]
    if kind in MODELS:
        check_files(cfg, entry)
    if kind == "lucas_model":
        mirror = MIRROR if entry["path"].startswith(MIRROR) else ""
        return LucasSeat(mirror + str(model_path(cfg, entry)))
    if kind == "lucas_script":
        return LucasSeat(f"script:{entry['style']}")
    if kind == "ryan_model":
        return RyanSeat(RoleCarryAgent.load(model_path(cfg, entry)))
    if kind == "ryan_role_script":
        return RyanRoleSeat(entry["row"])
    if entry["script"] == "comply":
        return RyanSeat(ComplianceAgent())
    if entry["script"] == "route":
        speed, follow = entry.get("speed", 1.0), entry.get("follow", 0.0)
        return RyanSeat(RouteAgent(cache=ROUTES, speed=speed, follow=follow))
    raise ValueError(f"{entry['id']}: script must be route or comply")
