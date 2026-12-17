"""Two copies of one brain with Stable-Baselines3 PPO on the open-floor Hidden-Goal Doorway.

Each Mover is its own policy instance: it acts only on its own 4-frame haptic
observation (what the in-house actors receive) and receives the shared team reward.
Both Movers use the same network weights (parameter sharing): every physics lane
appears to SB3 as two environments, one per Mover. Reset, reward and outcomes come
from the in-house `_PhysicsLane`, so only the learning code differs from our trainer.

Options: `--both-informed-frac` < 1 makes one Mover blind in the remaining episodes;
`--init-from DIR` continues from an earlier run's model and normalization statistics;
`--recurrent` uses sb3-contrib's RecurrentPPO (memory) instead of PPO.
`--any-direction`: bar start and goal both drawn anywhere in the box x in [0, 3.5],
y in [-0.9, 0.9], 0.75-3.0 m apart (progress reward = straight-line distance).
`--target-kl` / `--lr-decay`: optional PPO update-size controls (default off).
`--partner pool --partner-specs SPEC ...`: every lane is one learner next to a frozen saved partner (One-Post;
scripts/carry3d/sb3_pool.py).
"""

import argparse
import dataclasses
import sys
import zipfile
import json
import time
from collections import Counter
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from stable_baselines3.common.callbacks import BaseCallback, CallbackList, CheckpointCallback
from stable_baselines3.common.vec_env import SubprocVecEnv, VecEnv, VecNormalize

from cocarry.doorway import DOORWAY_DOCK_YS, POST_PARKED
from cocarry import corridor, onepost, postfloor, waypoint
from cocarry.env import FRAME_SIZE, HISTORY_FRAMES, POSITION_SCALE
from cocarry.doorway_train import DoorwayTrainConfig, _PhysicsLane

FAILURES = ("collision", "detach", "drop")
FAIL_REPLAY_CAP = 32  # --fail-replay: failed scenes kept per lane (oldest dropped)
PRACTICE_RADIUS_CAP = 0.70  # --post-radius-max upper bound (post edge still 1.40 m from walls, 0.75 m from start/goal)
BOX_X, BOX_Y, PAIR_DIST = (0.0, 3.5), (-0.9, 0.9), (0.75, 3.0)
# Tasks with one round post (the One-Post machinery: post slot, 2 s hold, 32 s limit, route rewards):
# onepost = One-Post Floor (8 x 8 m); corridor = 8 x 2.2 m corridor, post near the centre line, trips both ways
# (src/cocarry/corridor.py); postfloor = Post Floor (10 x 10 m, 3-7 m trips, post radius 0.4-0.8 m, 80% BLOCKED,
# 40 s limit; src/cocarry/postfloor.py). Scene-mix options that sample on the open floor stay onepost-only.
POST_TASKS = ("onepost", "corridor", "postfloor")


def task_floor(task: str) -> dict:
    """Per post task: inner wall faces, decision limit, parked doorway width, post radius range, default BLOCKED
    share and eval key."""
    if task == "postfloor":
        return {"arena": postfloor.POSTFLOOR_ARENA, "max_decisions": postfloor.MAX_DECISIONS,
                "parked_width": postfloor.PARKED_DOORWAY_WIDTH, "radius": postfloor.POST_RADIUS,
                "blocked_frac": postfloor.BLOCKED_FRAC, "eval_key": postfloor.POSTFLOOR_EVAL_KEY}
    return {"arena": corridor.CORRIDOR_ARENA if task == "corridor" else onepost.ONEPOST_ARENA,
            "max_decisions": onepost.MAX_DECISIONS, "parked_width": onepost.PARKED_DOORWAY_WIDTH,
            "radius": onepost.POST_RADIUS, "blocked_frac": onepost.BLOCKED_FRAC,
            "eval_key": onepost.ONEPOST_EVAL_KEY}


def sample_start_goal(rng):
    """Start and goal bar centres uniform in the box, rejected unless 0.75-3.0 m apart."""
    while True:
        s, g = (np.array([rng.uniform(*BOX_X), rng.uniform(*BOX_Y)]) for _ in range(2))
        if PAIR_DIST[0] <= np.linalg.norm(g - s) <= PAIR_DIST[1]:
            return s, g


# One-Post Floor (src/cocarry/onepost.py): 8 x 8 m walls, one round post, 2 s hold.

def onepost_eval_scenes(per_band):
    """Eval-only One-Post scenes: per_band scenes in each label (BLOCKED / CLEAR)
    -> {label: [(sx, sy, gx, gy, px, py, r)]}. Seeds SeedSequence([20261216, k])."""
    out = {"BLOCKED": [], "CLEAR": []}
    for sc in onepost.eval_scenes(2 * per_band):
        out[sc.label].append(sc.as_tuple())
    return out


def postfloor_eval_scenes(per_band):
    """Eval-only Post Floor scenes: per_band scenes in each label -> {label: [(sx, sy, gx, gy, px, py, r)]}.
    Seeds SeedSequence([postfloor.POSTFLOOR_EVAL_KEY, k])."""
    out = {"BLOCKED": [], "CLEAR": []}
    for sc in postfloor.eval_scenes(2 * per_band, blocked_share=0.5):
        out[sc.label].append(sc.as_tuple())
    return out


def corridor_eval_scenes(per_band):
    """Eval-only corridor scenes: per_band scenes per travel direction -> {"EAST"/"WEST": [(sx, sy, gx, gy, px, py, r)]}
    (post offset north / south alternating within each). Seeds SeedSequence([corridor.CORRIDOR_EVAL_KEY, k])."""
    out = {"EAST": [], "WEST": []}
    n = 4 * -(-per_band // 2)  # eval_scenes comes in groups of 4
    for sc in corridor.eval_scenes(n):
        if len(out[sc.direction.upper()]) < per_band:
            out[sc.direction.upper()].append(sc.as_tuple())
    return out


def compass_cells(near=0.8, far=1.6):
    """Eval cells: 8 compass directions x 2 distances, centred on the box middle."""
    mid = np.array([sum(BOX_X) / 2, sum(BOX_Y) / 2])
    cells = []
    for k, name in enumerate(("E", "NE", "N", "NW", "W", "SW", "S", "SE")):
        u = np.array([np.cos(k * np.pi / 4), np.sin(k * np.pi / 4)])
        for d in (near, far):
            s, g = mid - u * d / 2, mid + u * d / 2
            cells.append((f"{name}{d:g}", (float(s[0]), float(s[1]), float(g[0]), float(g[1]))))
    return cells


class PairEnv(gym.Env):
    """One physics lane; observation (2, 480) = each Mover's own frames; action (2, 3)."""

    def __init__(self, seed, width, success_radius, both_informed_frac,
                 goal_y=None, info_mode=None, random_goal=False,
                 any_direction=False, start_goal=None, task="openfloor", no_post=False,
                 hold_steps=None, route_progress=False, trip_progress=False,
                 route_margin=0.30, collision_cost=5.0, shaping_gamma=None, fail_clawback=True,
                 timeout_terminal=False, clearance_band=None, time_obs=False,
                 soft_contact_cost=None, frame_history=None, blocked_share=None,
                 blocked_share_ramp=None, near_goal_frac=0.0, lanes=1, post_range=None, post_fade=0.0,
                 action_hold=1, route_clamp=False, route_body=False, pass_bonus=0.0,
                 near_post_frac=0.0, near_post_fade=None, near_goal_fade=None, start_yaw_full=False,
                 route_width=False, post_ladder=False, fail_replay=0.0,
                 side_told_frac=0.0, side_told=None,
                 post_goal_frame=False, lookahead=False, blocked_share_final=0.5, post_radius_max=None, blank_parked=False,
                 learners_per_lane=2, waypoint_bonus=None, waypoint_shares=waypoint.DEFAULT_SHARES,
                 waypoint_case=None, waypoint_hidden=False, waypoint_pay=waypoint.PAY_ON, waypoint_guide=0.0,
                 waypoint_gamma=None, waypoint_done_flag=False, waypoint_shared=False):
        if (post_goal_frame or lookahead) and task not in POST_TASKS:
            raise ValueError("post_goal_frame / lookahead are One-Post options")
        if (post_goal_frame or lookahead) and post_range is not None:
            raise ValueError("post_goal_frame / lookahead cannot be combined with post_range (they would "
                             "show the post beyond the range)")
        if blank_parked and task not in POST_TASKS:
            raise ValueError("blank_parked is a One-Post option")
        # blank_parked: obstacle slots 0-1 (the two parked doorway boxes, PARKED_SLOTS) set to zeros in every
        # frame of every observation this env returns (blank_parked_slots in _obs)
        self.blank_parked = bool(blank_parked)
        if task == "corridor" and (blocked_share is not None or near_goal_frac or near_post_frac or post_ladder
                                   or fail_replay or post_radius_max is not None):
            raise ValueError("blocked_share / near_goal_frac / near_post_frac / post_ladder / fail_replay / "
                             "post_radius_max sample on the One-Post floor: not with task corridor")
        floor = task_floor(task) if task in POST_TASKS else None
        if task in POST_TASKS:
            width = floor["parked_width"]  # doorway boxes outside the walls
        config = DoorwayTrainConfig(
            fixed_width=width,
            both_informed_frac=None if info_mode else both_informed_frac,
            success_radius=success_radius,
            clean_self_play=True,
            straight_line_progress=any_direction or start_goal is not None or task in POST_TASKS,
            **({"post_radius": float(np.mean(floor["radius"])),
                "goal_dwell_steps": onepost.HOLD_STEPS if hold_steps is None else hold_steps,
                "max_decision_steps": floor["max_decisions"],
                "arena_bounds": floor["arena"],
                "route_progress": route_progress, "trip_progress": trip_progress,
                "route_margin": route_margin, "collision_cost": collision_cost,
                "route_clamp": route_clamp, "route_body": route_body, "route_width": route_width,
                "fail_clawback": fail_clawback,
                "shaping_gamma": shaping_gamma, "clearance_band": clearance_band,
                "clearance_post": not no_post, "timeout_terminal": timeout_terminal,
                "soft_collision_cost": soft_contact_cost}
               if task in POST_TASKS else {}),
        )
        self.timeout_terminal = timeout_terminal
        self.time_obs = time_obs  # append the fraction of the time limit left to each Mover's input
        self.post_range = post_range  # limited-range post sensing (mask_far_post); None = always seen
        self.post_fade = float(post_fade or 0.0)  # 0 = hard edge; > 0 = smooth fade width (m), footprint geometry
        # frame_history: each Mover sees its last N frames instead of the env's 4 (None = the env's 4)
        self.frame_history = None if frame_history in (None, HISTORY_FRAMES) else int(frame_history)
        # action_hold: each policy action is applied for this many env decisions (rewards summed, stopping at an
        # episode end). With a hold, the 4-frame history is rebuilt from one frame per policy step (as Seat does
        # in the evaluators), so it spans the last 4 policy steps rather than the last 4 env decisions.
        self.action_hold = int(action_hold)
        if self.action_hold > 1 and self.frame_history is None:
            self.frame_history = HISTORY_FRAMES
        # post_goal_frame / lookahead: extra numbers written into spare obstacle slots 3 / 4 of each newest
        # frame (onepost.GOAL_FRAME_SLOT / LOOKAHEAD_SLOT) when the lane builds a scene, i.e. from the state
        # at that decision (also the final state of an episode, before the lane resets). The history is then
        # rebuilt here from newest frames (as Seat does), so every frame in it carries its own numbers.
        self.post_goal_frame, self.lookahead = bool(post_goal_frame), bool(lookahead)
        if (self.post_goal_frame or self.lookahead) and self.frame_history is None:
            self.frame_history = HISTORY_FRAMES
        # private waypoint (docs/carry3d/runs/postfloor/PLAN.md stage 3, cocarry.waypoint): per trip a case
        # (end0 / end1 / both on opposite sides / none / same = both ends hold the matched spot) and spots beside the post, drawn from the lane's own stream
        # SeedSequence([seed, 23, trip]) after the scene (scene and yaw draws unchanged); a holder sees its spot in
        # obstacle slot 6 and earns waypoint_bonus if the Bar centre passed within 0.4 m of it (clean decision), paid
        # at the trip's success only (waypoint.PAY_ON, user decision Dec 17) as a private per-end reward
        # (end_bonus_fn). None = off. waypoint_hidden: drawn, tracked and paid the same, but slot 6 stays 0 for both
        # ends (nobody sees a spot); the draws are the same as without it. Design options (RUNS.md section 4; all
        # training reward / input only, defaults = the runs before them): waypoint_pay "hit" pays B on the hit
        # decision; waypoint_guide K > 0 adds potential-based guidance toward each holder's spot until it is hit
        # (waypoint.BonusTracker; gamma = waypoint_gamma, the run's PPO gamma); waypoint_done_flag writes slot-6 entry
        # 103 = 1 once that end hit its spot; waypoint_shared pays every payment to both ends.
        self.waypoint_on = waypoint_bonus is not None
        extras = waypoint_hidden or waypoint_pay != waypoint.PAY_ON or waypoint_guide or waypoint_done_flag \
            or waypoint_shared
        if extras and not self.waypoint_on:
            raise ValueError("waypoint_hidden / _pay / _guide / _done_flag / _shared need waypoint_bonus")
        self.wp_hidden, self.wp_done_flag = bool(waypoint_hidden), bool(waypoint_done_flag)
        self.wp_guide = float(waypoint_guide or 0.0)
        if self.wp_guide and (waypoint_gamma is None or int(action_hold) != 1):
            raise ValueError("waypoint_guide needs waypoint_gamma (the PPO gamma) and action_hold 1 (gamma is per "
                             "env decision)")
        if self.waypoint_on:
            if task not in ("onepost", "postfloor") or no_post:
                raise ValueError("waypoint needs task onepost or postfloor with the post")
            if side_told_frac or side_told is not None:
                raise ValueError("waypoint replaces the told side; not both")
            if not (np.isfinite(waypoint_bonus) and waypoint_bonus >= 0):
                raise ValueError("waypoint_bonus must be finite and >= 0")
            # the spot is given in the holder's goal-line frame (from the true goal): every holder must know the
            # goal, i.e. both ends informed on every trip
            if not (info_mode == "both" or (info_mode is None and both_informed_frac == 1.0)):
                raise ValueError("waypoint needs both ends informed of the goal (info_mode 'both', or "
                                 "both_informed_frac 1.0 with no info_mode)")
            # eval: waypoint_case forces one case; the lane's spot stream is unchanged, so the same scene and seed
            # give the same matched spot under every case
            waypoint_shares = (waypoint.case_shares(waypoint_case) if waypoint_case is not None
                               else waypoint.validate_shares(waypoint_shares))
            # slot 6 is written into newest frames: rebuild the history from them (as Seat does in the evaluators),
            # so every frame carries its own slot 6. Before Dec 17 (review finding 5) these two lines sat after the
            # raise below and never ran: runs without --post-goal-frame / --lookahead / --action-hold / a
            # --frame-history then had slot 6 in the newest frame only (WAYPOINT_FRAMES records the fixed layout).
            if self.frame_history is None:
                self.frame_history = HISTORY_FRAMES
        elif waypoint_case is not None:
            raise ValueError("waypoint_case needs waypoint_bonus (0 for eval)")
        self.wp_bounds = task_floor(task)["arena"] if self.waypoint_on else None
        self.wp_shares, self.wp_draws, self.wp, self.wp_last, self._wp_pending = waypoint_shares, 0, None, None, None
        self.wp_tracker = waypoint.BonusTracker((waypoint_bonus or 0.0, waypoint_bonus or 0.0), pay_on=waypoint_pay,
                                                guide=self.wp_guide,
                                                gamma=1.0 if waypoint_gamma is None else waypoint_gamma,
                                                shared=waypoint_shared)
        self._setup_side_told(seed, side_told_frac, side_told, task=task, no_post=no_post, start_goal=start_goal,
                              near_goal_frac=near_goal_frac, near_post_frac=near_post_frac, post_ladder=post_ladder,
                              fail_replay=fail_replay, pass_bonus=pass_bonus)
        self._hist = None
        self.lane = _PhysicsLane(np.random.SeedSequence(seed), config)
        if self.post_goal_frame or self.lookahead or self.side_on or self.waypoint_on:
            lane_scene = self.lane._scene

            def feature_scene(obs):
                return self._add_features(lane_scene(obs))

            self.lane._scene = feature_scene
        # training scene mix (One-Post): BLOCKED share, optionally ramped linearly to 0.5 over
        # blocked_share_ramp robot-steps (estimated per lane as own decisions x 2 robots x lanes),
        # and the share of tries that start near the goal (finish practice)
        self.blocked_share, self.blocked_share_ramp = blocked_share, blocked_share_ramp
        self.blocked_share_final = float(blocked_share_final)  # where the ramp ends (default 0.5)
        # larger practice posts (training only): radius uniform in [POST_RADIUS[0], post_radius_max]
        if post_radius_max is not None and not (task == "onepost" and not no_post and start_goal is None
                                                 and not post_ladder
                                                 and onepost.POST_RADIUS[1] <= post_radius_max <= PRACTICE_RADIUS_CAP):
            raise ValueError(f"post_radius_max needs One-Post training with the post, no ladder, and a value in "
                             f"[{onepost.POST_RADIUS[1]}, {PRACTICE_RADIUS_CAP}]")
        self.task = task
        self.radius_range = ((postfloor.POST_RADIUS if task == "postfloor" else onepost.POST_RADIUS)
                             if post_radius_max is None else (onepost.POST_RADIUS[0], float(post_radius_max)))
        self.near_goal_frac, self.lanes, self.decisions = near_goal_frac, lanes, 0
        # robot-steps per lane decision for the schedules below (ramps / fades): 2 in self-play (both Movers are
        # learner samples), 1 with --partner pool (one learner per lane, the other end a frozen partner)
        self.learners_per_lane = int(learners_per_lane)
        # practice starts just before the post: share of BLOCKED tries, fading to 0 over near_post_fade robot-steps
        self.near_post_frac, self.near_post_fade = near_post_frac, near_post_fade
        self.near_post_starts = self.near_post_tries = 0
        self.near_goal_fade = near_goal_fade  # robot-steps over which near_goal_frac fades to 0 (None = constant)
        # post ladder (training only): BLOCKED-only scenes with the post radius range of rung ladder_rung
        # (onepost.ladder_radius_range); the rung is pushed in by LadderCallback (set_ladder_rung) from the
        # main process, which judges success over a window shared by all lanes. scene_rung = the rung the
        # current scene was drawn at (reported with its outcome)
        self.post_ladder, self.ladder_rung, self.scene_rung = bool(post_ladder), 0, None
        # failure replay (training only): BLOCKED scenes that ended in a collision without passing the post
        # are queued (cap FAIL_REPLAY_CAP, oldest dropped) and redrawn with probability fail_replay at later
        # resets of this lane until one try passes them (success or a clean passage past the post)
        self.fail_replay, self.replay_queue, self.replay_tries = float(fail_replay or 0.0), [], 0
        self.replays, self.replay_entry, self.scene_yaw, self.ep_passed = 0, None, None, False
        if (self.post_ladder or self.fail_replay) and (task != "onepost" or no_post or start_goal is not None):
            raise ValueError("post_ladder / fail_replay are One-Post training options (with the post, no start_goal)")
        fixed = {k: v for k, v in (("goal_y", goal_y), ("info_mode", info_mode)) if v is not None}
        goal_rng = np.random.default_rng(np.random.SeedSequence([seed, 7]))
        self.scene = None  # One-Post Floor / corridor: the current onepost.Scene (corridor.CorridorScene)
        if fixed or random_goal or any_direction or start_goal is not None or task in POST_TASKS:
            reset = self.lane.env.reset

            def patched_reset(*a, **k):
                extra = dict(fixed)
                if task in POST_TASKS:
                    if start_goal is not None:
                        sx, sy, gx, gy, px, py, r = start_goal
                        sc = onepost.Scene((sx, sy), (gx, gy), (px, py), r, "given")
                        if task == "corridor":
                            sc = corridor.as_scene((sc.start, sc.goal, sc.post, sc.radius, "BLOCKED"))
                    elif task == "corridor":
                        sc = corridor.sample_scene(goal_rng)
                    elif task == "postfloor":
                        sc = postfloor.sample_scene(goal_rng, self.current_blocked_share(), self.radius_range)
                    elif self.post_ladder:
                        sc = onepost.sample_scene(goal_rng, 1.0, onepost.ladder_radius_range(self.ladder_rung))
                    else:
                        sc = onepost.sample_scene(goal_rng, self.current_blocked_share(), self.radius_range)
                        if self.near_goal_frac and goal_rng.random() < self.current_near_goal_share():
                            sc = onepost.near_goal_start(sc, goal_rng)
                    practice = None
                    if sc.label == "BLOCKED" and self.near_post_frac and start_goal is None:
                        # own stream (lane seed, BLOCKED-try count), so the scene and yaw draws stay the
                        # same as without practice starts
                        self.near_post_tries += 1
                        prng = np.random.default_rng(np.random.SeedSequence([seed, 13, self.near_post_tries]))
                        if prng.random() < self.current_near_post_share():
                            practice = onepost.near_post_start(sc, prng)
                    # training only (start_goal None): the start angle from the whole half circle (the Bar is
                    # the same after a half turn) instead of within 5 degrees; the same single draw either way
                    span = 90.0 if (start_yaw_full and start_goal is None) else 5.0
                    yaw = float(np.deg2rad(goal_rng.uniform(-span, span)))
                    if practice is not None:
                        sc, yaw = practice
                        self.near_post_starts += 1
                    self.replay_entry = None
                    if self.fail_replay and self.replay_queue:
                        # own stream (lane seed, replay-try count), drawn after the base scene, so the base
                        # scene and yaw draws are the same with or without replay
                        self.replay_tries += 1
                        rrng = np.random.default_rng(np.random.SeedSequence([seed, 17, self.replay_tries]))
                        if rrng.random() < self.fail_replay:
                            self.replay_entry = self.replay_queue[int(rrng.integers(len(self.replay_queue)))]
                            sc, yaw = self.replay_entry
                            self.replays += 1
                    self.scene, self.scene_yaw, self.ep_passed = sc, yaw, False
                    self.scene_rung = self.ladder_rung if self.post_ladder else None
                    if self.side_on:
                        self._draw_side(sc)
                    if self.waypoint_on:
                        self.wp_draws += 1
                        wrng = np.random.default_rng(np.random.SeedSequence([seed, 23, self.wp_draws]))
                        self.wp = waypoint.draw(wrng, sc, self.wp_bounds, self.wp_shares)
                        self.wp_tracker.reset(self.wp.spots, probe=self.wp.probe, origin=sc.start)
                    # no_post: same scenes and finish, post parked outside the walls
                    extra.update(bar_pose=(*map(float, sc.start), yaw), goal_x=float(sc.goal[0]),
                                 goal_y=float(sc.goal[1]),
                                 post_center=POST_PARKED if no_post else sc.post,
                                 post_size=float(sc.radius))
                elif any_direction or start_goal is not None:
                    if start_goal is not None:
                        sx, sy, gx, gy = start_goal
                    else:
                        (sx, sy), (gx, gy) = sample_start_goal(goal_rng)
                    yaw = float(np.deg2rad(goal_rng.uniform(-5, 5)))
                    extra.update(bar_pose=(float(sx), float(sy), yaw),
                                 goal_x=float(gx), goal_y=float(gy))
                elif random_goal and goal_y is None:
                    # Requested spot anywhere on the dock line between the outer docks.
                    extra["goal_y"] = float(goal_rng.uniform(-0.9, 0.9))
                return reset(*a, **{**k, **extra})

            self.lane.env.reset = patched_reset
        self.width = width
        self.pass_bonus, self.passed_post = float(pass_bonus), False
        if self.pass_bonus and task not in POST_TASKS:
            raise ValueError("pass_bonus is a One-Post option")
        self.last_bar_xy, self.step_forces = None, []
        self.label_last = None  # post tasks: the finished trip's scene label (BLOCKED / CLEAR), sent as info["scene"]
        # private per-end rewards (e.g. the waypoint bonus): a callable (scene, lane step result) -> (2,) array or
        # None, called after every env decision. Paid on top of the shared team reward: PairEnv reports the sum
        # of the decision(s) as info["end_bonus"] only when it is non-zero (so the shared-memory fast path still
        # carries every other step), and RobotVecEnv / sb3_pool.PoolLaneEnv add each end's share to that end.
        self.end_bonus_fn = self._take_waypoint_bonus if self.waypoint_on else None
        env_step = self.lane.env.step

        def recording_step(actions):
            result = env_step(actions)
            info = result[2]
            self.last_bar_xy = info.bar_pose[:2].copy()
            self.step_forces.append(float(np.max(info.peak_wrist_force_norms)))
            if self.side_told_frac:  # training: passing the post on the wrong side ends the episode
                result = self._judge_side(result)
            if self.waypoint_on and self.wp is not None:  # before the lane resets into the next scene
                self._wp_pending = self.wp_tracker.step(self.last_bar_xy, result[1])
                if result[1] is not None:  # hits on clean decisions only; decisions = when (-1 never)
                    tr = self.wp_tracker
                    # the finished trip's own draw (the lane resets into the next trip right after this)
                    self.wp_last = {"case": self.wp.case, "hit": [bool(h) for h in tr.hit],
                                    "hit_decision": [int(d) for d in tr.hit_decision],
                                    "probe_hit": bool(tr.probe_hit),
                                    "assigned": [bool(h) for h in self.wp.holders],
                                    "probe": [float(v) for v in self.wp.probe],
                                    "sides": [int(v) for v in self.wp.sides],
                                    "probe_side": int(self.wp.probe_side),
                                    "spots": [None if p is None else [float(v) for v in p] for p in self.wp.spots]}
                    if self.wp_guide:  # guidance each end received this trip (after --waypoint-shared)
                        self.wp_last["guide"] = [float(v) for v in tr.guide_sum]
                        self.wp_last["guide_disc"] = [float(v) for v in tr.guide_disc]
            if self.fail_replay:  # before the lane resets into the next scene
                self._track_replay(result[1])
            if result[1] is not None and self.scene is not None:  # the finished trip's label (log only)
                self.label_last = self.scene.label
            return result

        self.lane.env.step = recording_step
        self._next = self._obs(self.lane.reset(width), fresh=True)
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, self._next.shape, np.float32)
        self.action_space = gym.spaces.Box(-1.0, 1.0, (2, 3), np.float32)

    def _add_features(self, scene):
        """Write the optional features into the newest frame of a lane scene (state = the lane's now)."""
        obs = np.array(scene.obs, np.float32, copy=True)
        latest = obs[:, -1]
        if self.post_goal_frame:
            latest[:, onepost.GOAL_FRAME_SLOT] = onepost.post_goal_frame_slot(latest)
        if self.lookahead:
            post = self.lane.env.obstacles[2]
            latest[:, onepost.LOOKAHEAD_SLOT] = onepost.lookahead_slot(
                self.lane.env.telemetry(), post.center, post.radius)
        if self.side_on:
            self._write_side(latest)
        if self.waypoint_on and self.wp is not None:  # hidden: zeros for both ends, as for "none"
            waypoint.write(latest, self.lane.env.telemetry().bar_pose[:2], self.scene.goal,
                           (None, None) if self.wp_hidden else self.wp.spots,
                           tuple(self.wp_tracker.hit) if self.wp_done_flag else (False, False))
        return dataclasses.replace(scene, obs=obs)

    def _take_waypoint_bonus(self, scene, t):
        """end_bonus_fn with the waypoint on: the bonus the tracker paid at this env decision (or None)."""
        b, self._wp_pending = self._wp_pending, None
        return b

    def current_blocked_share(self) -> float:
        """BLOCKED share for the next training scene (onepost default when not set)."""
        if self.blocked_share is None:
            return postfloor.BLOCKED_FRAC if self.task == "postfloor" else onepost.BLOCKED_FRAC
        if not self.blocked_share_ramp:
            return self.blocked_share
        done = min(1.0, self.decisions * self.learners_per_lane * self.lanes / self.blocked_share_ramp)
        return self.blocked_share + (self.blocked_share_final - self.blocked_share) * done

    def current_near_goal_share(self) -> float:
        """Share of tries that start near the goal (constant, or fading linearly to 0 over near_goal_fade)."""
        if not self.near_goal_fade:
            return self.near_goal_frac
        done = min(1.0, self.decisions * self.learners_per_lane * self.lanes / self.near_goal_fade)
        return self.near_goal_frac * (1.0 - done)
    def set_ladder_rung(self, rung: int) -> int:
        """Post ladder: draw later scenes at this rung (from LadderCallback in the main process). The scene
        in progress keeps its rung. The failure-replay queue is dropped (its posts belong to the old rung)."""
        if not self.post_ladder:
            raise ValueError("set_ladder_rung needs post_ladder")
        onepost.ladder_radius_range(int(rung))  # range check
        if int(rung) != self.ladder_rung:
            self.ladder_rung, self.replay_queue = int(rung), []
        return self.ladder_rung

    def _track_replay(self, outcome) -> None:
        """Failure replay bookkeeping for one env decision (outcome None while the episode runs)."""
        sc = self.scene
        if sc is None or sc.label != "BLOCKED":
            return
        if outcome not in FAILURES and not self.ep_passed:
            along, _ = onepost.line_frame(sc, np.asarray([self.last_bar_xy, sc.post]))
            self.ep_passed = bool(along[0] >= along[1])  # clean passage past the post (pass-bonus test)
        if outcome is None:
            return
        passed = self.ep_passed or outcome == "success"
        if self.replay_entry is not None:
            if passed and self.replay_entry in self.replay_queue:
                self.replay_queue.remove(self.replay_entry)
        elif outcome == "collision" and not passed and self.scene_rung == (
                self.ladder_rung if self.post_ladder else None):
            self.replay_queue.append((sc, self.scene_yaw))
            del self.replay_queue[:-FAIL_REPLAY_CAP]

    def current_near_post_share(self) -> float:
        """Share of BLOCKED tries that start just before the post (fades linearly to 0)."""
        if not self.near_post_frac:
            return 0.0
        done = min(1.0, self.decisions * self.learners_per_lane * self.lanes / self.near_post_fade)
        return self.near_post_frac * (1.0 - done)

    def _frames(self, scene, fresh):
        frames = scene.obs.reshape(2, -1, FRAME_SIZE).astype(np.float32)
        if self.frame_history is None:
            return frames.reshape(2, -1)
        latest = frames[:, -1]
        if fresh or self._hist is None:  # a new episode starts with its first frame repeated, as the env does
            self._hist = np.repeat(latest[:, None], self.frame_history, axis=1)
        else:
            self._hist = np.concatenate([self._hist[:, 1:], latest[:, None]], axis=1)
        return self._hist.reshape(2, -1).copy()

    def _obs(self, scene, left=None, fresh=False):
        obs = mask_far_post(self._frames(scene, fresh), self.post_range, self.post_fade)
        if self.blank_parked:
            obs = blank_parked_slots(obs)
        if not self.time_obs:
            return obs
        if left is None:
            env = self.lane.env
            left = 1.0 - env.decision_steps / env.max_decision_steps
        return np.concatenate([obs, np.full((2, 1), left, np.float32)], axis=1)

    def reset(self, *, seed=None, options=None):
        if self._next is None:
            self._next = self._obs(self.lane.reset(self.width), fresh=True)
            self.passed_post = False
        obs, self._next = self._next, None
        self.step_forces = []
        return obs, {}

    def step(self, action):
        self.decisions += 1  # policy steps (the blocked-share ramp counts robot samples)
        action = np.clip(np.asarray(action, np.float32), -1, 1)
        reward = 0.0
        rung = self.scene_rung
        told = sum(self.side_mask) if self.side_told_frac else None  # the episode in progress
        end_bonus = None
        for _ in range(self.action_hold):
            scene = self.scene  # the lane resets into a new scene when this step ends the episode
            t = self.lane.step(action, self.width)
            reward += t.reward + self._pass_bonus(scene, t.outcome)
            if self.end_bonus_fn is not None:
                b = self.end_bonus_fn(scene, t)
                if b is not None and np.any(b):
                    end_bonus = np.asarray(b, np.float64) + (0.0 if end_bonus is None else end_bonus)
            if t.outcome is not None:
                self.passed_post = False
                break
        if t.outcome == "wrong_side":  # the time cost of waiting out the clock, as a timeout pays
            reward, self.side_cost = reward - self.side_cost, 0.0
        if t.outcome is None:
            return self._obs(t.scene), reward, False, False, ({} if end_bonus is None else {"end_bonus": end_bonus})
        # the timeout frame continues the old episode's history, so take it before the new one starts
        last = self._obs(t.timeout_scene, 0.0) if t.outcome == "timeout" else None
        self._next = self._obs(t.scene, fresh=True)  # the lane already reset
        info = {"outcome": t.outcome}
        if end_bonus is not None:
            info["end_bonus"] = end_bonus
        if self.waypoint_on and self.wp_last is not None:
            info["waypoint"], self.wp_last = self.wp_last, None
        if told is not None:
            info["side_told"] = told
        if self.label_last is not None:
            info["scene"], self.label_last = self.label_last, None
        if self.post_ladder:
            info["ladder_rung"] = rung  # the rung the ended episode was drawn at
        if t.outcome == "timeout":
            if self.timeout_terminal:  # deadline test: the time limit is a real end, no bootstrap
                return last, reward, True, False, info
            return last, reward, False, True, info
        return self._next, reward, True, False, info


    def _pass_bonus(self, scene, outcome) -> float:
        """Clean-pass bonus (training only): pass_bonus once per BLOCKED episode, the first time the Bar
        centre gets past the post along the start->goal line (onepost_eval's passage test) with the episode
        still clean (collision, detach and drop end it); kept whatever happens later (not clawed back)."""
        if not self.pass_bonus or self.passed_post or scene is None or scene.label != "BLOCKED" \
                or outcome in FAILURES:
            return 0.0
        along, _ = onepost.line_frame(scene, np.asarray(self.last_bar_xy)[None])
        post_along, _ = onepost.line_frame(scene, np.asarray(scene.post)[None])
        if along[0] >= post_along[0]:
            self.passed_post = True
            return float(self.pass_bonus)
        return 0.0

    def _setup_side_told(self, seed, frac, fixed, *, task, no_post, start_goal, near_goal_frac, near_post_frac,
                         post_ladder, fail_replay, pass_bonus) -> None:
        """Side-told One-Post (cocarry.sidetold). frac (training, --side-told): in a BLOCKED scene, with
        probability frac a play z (+1 left / -1 right of the post seen from start to goal) is told to one Mover or
        both (sidetold.draw; own stream, so the scene draws do not change); the route shaping then follows side z
        and passing the post on the other side ends the episode as "wrong_side". fixed (eval): (z, told end 0,
        told end 1) for every episode, no wrong-side ending. Told Movers read z in their frames at
        sidetold.SIDE_INDEX; the others read 0."""
        frac = float(frac or 0.0)
        if not 0.0 <= frac <= 1.0:
            raise ValueError("side_told_frac must be in [0, 1]")
        if frac and fixed is not None:
            raise ValueError("side_told_frac (training draw) and side_told (fixed, eval) are alternatives")
        if frac and (task != "onepost" or no_post or start_goal is not None or near_goal_frac or near_post_frac
                     or post_ladder or fail_replay or pass_bonus):
            raise ValueError("side_told_frac needs One-Post training with the post (no start_goal) and no "
                             "near_goal_frac / near_post_frac / post_ladder / fail_replay / pass_bonus")
        if fixed is not None:
            z, t0, t1 = fixed
            if task != "onepost" or no_post or ((t0 or t1) and float(z) not in (1.0, -1.0)):
                raise ValueError("side_told needs task onepost with the post and z = +1 (left) or -1 (right)")
            fixed = (float(z), bool(t0), bool(t1))
        self.side_told_frac, self.side_fixed, self.side_seed = frac, fixed, seed
        self.side_on = bool(frac) or fixed is not None
        if self.side_on and self.frame_history is None:  # z is written into newest frames: rebuild the history
            self.frame_history = HISTORY_FRAMES
        self.side_z, self.side_mask, self.side_judged, self.side_cost, self.side_draws = 0.0, (False, False), \
            False, 0.0, 0

    def _draw_side(self, sc) -> None:
        """Per episode (from the scene reset): z and who is told; the lane's route side follows z."""
        from cocarry import sidetold

        z, mask = 0.0, (False, False)
        if self.side_fixed is not None:
            z, mask = self.side_fixed[0], self.side_fixed[1:]
            if not any(mask):
                z = 0.0
        elif sc.label == "BLOCKED":
            self.side_draws += 1
            z, mask = sidetold.draw(np.random.default_rng(np.random.SeedSequence([self.side_seed, 19,
                                                                                  self.side_draws])),
                                    self.side_told_frac)
        self.side_z, self.side_mask, self.side_judged = z, tuple(mask), False  # side_cost: step consumes it
        self.lane.route_side = sidetold.barrier_direction(sc, z) if z else None

    def _write_side(self, latest) -> None:
        from cocarry import sidetold

        sidetold.write_side(latest, self.side_z, self.side_mask)

    def _judge_side(self, result):
        """Training: the first env decision whose Bar centre is at or past the post (along the start->goal
        line) judges the side; on side -z a still-running episode ends with outcome "wrong_side". The cost
        (added in step) is the time cost of the decisions left, what waiting out the clock to a timeout pays."""
        obs, outcome, info = result
        if not self.side_z or self.side_judged or outcome is not None:
            return result
        from cocarry import sidetold

        side = sidetold.crossing_side(self.scene, self.last_bar_xy)
        if side is None:
            return result
        self.side_judged = True
        if sidetold.SIDES[side] == self.side_z:
            return result
        env = self.lane.env
        self.side_cost = sidetold.TIME_COST * (env.max_decision_steps - env.decision_steps)
        return obs, "wrong_side", info


class RobotVecEnv(VecEnv):
    """Expose N pair lanes as 2N single-Mover environments sharing one policy."""

    def __init__(self, pairs: VecEnv):
        self.pairs = pairs
        obs_dim = pairs.observation_space.shape[1]
        super().__init__(
            2 * pairs.num_envs,
            gym.spaces.Box(-np.inf, np.inf, (obs_dim,), np.float32),
            gym.spaces.Box(-1.0, 1.0, (3,), np.float32),
        )

    def reset(self):
        return self.pairs.reset().reshape(self.num_envs, -1)

    def step_async(self, actions):
        self.pairs.step_async(np.asarray(actions).reshape(-1, 2, 3))

    def step_wait(self):
        obs, rewards, dones, infos = self.pairs.step_wait()
        robot_rewards = np.repeat(rewards, 2)
        robot_infos = []
        for lane, info in enumerate(infos):
            bonus = info.get("end_bonus")
            for end in range(2):
                item = {k: v for k, v in info.items() if k not in ("terminal_observation", "end_bonus")}
                if "terminal_observation" in info:
                    item["terminal_observation"] = info["terminal_observation"][end]
                if bonus is not None:  # private per-end reward (PairEnv.end_bonus_fn)
                    robot_rewards[2 * lane + end] += bonus[end]
                    item["end_bonus"] = float(bonus[end])
                if end == 1:
                    item.pop("outcome", None)  # count each episode once
                robot_infos.append(item)
        return (
            obs.reshape(self.num_envs, -1),
            robot_rewards,
            np.repeat(dones, 2),
            robot_infos,
        )

    def close(self):
        self.pairs.close()

    def get_attr(self, attr_name, indices=None):
        return [None] * self.num_envs

    def set_attr(self, attr_name, value, indices=None):
        pass

    def env_method(self, method_name, *args, indices=None, **kwargs):
        return [None] * self.num_envs

    def env_is_wrapped(self, wrapper_class, indices=None):
        return [False] * self.num_envs

    def seed(self, seed=None):
        return [None] * self.num_envs


class StdFloor(BaseCallback):
    """Clamps the policy's log std from below at log(min_std) before every rollout (so every
    rollout samples with spread >= min_std; the update itself is unchanged)."""

    def __init__(self, min_std: float):
        super().__init__()
        self.floor = float(np.log(min_std))

    def _on_rollout_start(self) -> None:
        clamp_log_std(self.model, self.floor)
        # the spread this rollout samples with (SB3's train/std is the after-update value)
        self.logger.record("train/rollout_std", float(self.model.policy.log_std.detach().exp().mean()))

    def _on_step(self) -> bool:
        return True


class LadderCallback(BaseCallback):
    """Post ladder (--post-ladder): one success window shared by all lanes, kept in the main process.

    Every finished episode reports its outcome and the rung it was drawn at (info["ladder_rung"]); only
    episodes drawn at the current rung count. Once the last `window` of them succeed at >= `bar`, the rung
    goes up by one, the window restarts empty, and the new rung is pushed to every lane process with
    pairs.env_method("set_ladder_rung", k) (it applies from each lane's next reset). The rung and window
    success go to progress.csv (ladder/*) every update; each change is also printed (run.out)."""

    def __init__(self, pairs, window: int, bar: float = 0.8, rungs: int = onepost.LADDER_RUNGS):
        super().__init__()
        from collections import deque

        self.pairs, self.bar, self.rungs, self.rung = pairs, float(bar), int(rungs), 0
        self.recent = deque(maxlen=int(window))
        self.changes = []  # (robot_steps, new rung, window success that passed)

    def window_success(self):
        return sum(self.recent) / len(self.recent) if self.recent else None

    def _on_step(self) -> bool:
        for info in self.locals["infos"]:
            if "outcome" in info and info.get("ladder_rung") == self.rung:
                self.recent.append(info["outcome"] == "success")
        rate = self.window_success()
        if (self.rung < self.rungs - 1 and len(self.recent) == self.recent.maxlen and rate >= self.bar):
            self.rung += 1
            self.recent.clear()
            self.pairs.env_method("set_ladder_rung", self.rung)
            steps = int(self.num_timesteps)
            self.changes.append((steps, self.rung, rate))
            lo, hi = onepost.ladder_radius_range(self.rung, self.rungs)
            print(f"post ladder: rung {self.rung} (radius {lo:.3f}-{hi:.3f} m) at {steps} robot-steps; "
                  f"window success {rate:.3f}", flush=True)
        return True

    def _on_rollout_end(self) -> None:
        rate = self.window_success()
        self.logger.record("ladder/rung", self.rung)
        self.logger.record("ladder/window_episodes", len(self.recent))
        self.logger.record("ladder/window_success", float("nan") if rate is None else rate)


def clamp_log_std(model, floor: float) -> None:
    import torch as _torch

    with _torch.no_grad():
        model.policy.log_std.clamp_(min=floor)


class OutcomeLog(BaseCallback):
    """Writes per-update outcome counts. With `plateau` = (arm, gain, patience, window) it also
    stops training once it has levelled off: after the success rate over the last `window`
    Mover-steps first passes `arm`, stop when `patience` Mover-steps pass without a new best
    that beats the old best by more than `gain`. The decision is written to plateau.json."""

    def __init__(self, path: Path, plateau=None, side_told=False, pool=None):
        super().__init__()
        self.path, self.counts, self.start = path, Counter(), time.time()
        # --partner pool: partner names; rows also carry "pool" = {name / mirror0|1 / end0|1: [episodes, successes]}
        # and progress.csv pool/success_<key> (success rate this update, nan without episodes)
        self.pool, self.by_partner = (list(pool) if pool else None), Counter()
        # --side-told: rows also carry wrong_side and told1_n / told1_success (one Mover told), told2_* (both told)
        self.side_told, self.told = bool(side_told), Counter()
        # --waypoint-bonus: rows also carry "waypoint" = {case: {count: value}} (_count_waypoint; case end0 / end1 /
        # both / none / same = who held a spot; with --partner pool also us / partner = the learner's end held it alone)
        # and progress.csv waypoint/<case>_n and waypoint/<case>_<count> rates
        self.wp = Counter()
        # post tasks: rows also carry "scene" = {BLOCKED|CLEAR: [trips, successes]}; progress.csv scene/blocked_frac
        # (share of finished trips that were BLOCKED) and scene/<label>_success
        self.labels = Counter()
        self.plateau, self.rows, self.best, self.best_step = plateau, [], None, 0
        self.armed_step, self.stop = None, False

    def _on_step(self) -> bool:
        for info in self.locals["infos"]:
            if "outcome" in info:
                self.counts[info["outcome"]] += 1
                if info.get("side_told"):  # 1 = one Mover told, 2 = both
                    self.told[f"told{info['side_told']}_n"] += 1
                    self.told[f"told{info['side_told']}_success"] += info["outcome"] == "success"
                if "waypoint" in info:
                    self._count_waypoint(info)
                if info.get("scene") in ("BLOCKED", "CLEAR"):  # post tasks: trips and successes by scene label (checks the BLOCKED ramp)
                    self.labels[f"{info['scene']}_n"] += 1
                    self.labels[f"{info['scene']}_success"] += info["outcome"] == "success"
                if self.pool is not None and "partner" in info:
                    for key in (info["partner"], f"mirror{info['mirror']}", f"end{info['learner_end']}"):
                        self.by_partner[f"{key}_n"] += 1
                        self.by_partner[f"{key}_success"] += info["outcome"] == "success"
        return not self.stop

    def _count_waypoint(self, info) -> None:
        """Per case (and us / partner with --partner pool): n, success, holder hits (single holder), end 0 / end 1 /
        both / neither hits ("both" case; a hit = passed within 0.4 m on a clean decision, possibly one after the
        other, so "both" hits are not exclusive), first hitter, the hidden matched probe spot's hits (the chance
        control, every case), and hits on successful trips; "same" (one shared spot): end 0 / end 1 / both / neither
        hits and both-hit successes. With --waypoint-guide also guide0 / guide1 = guidance each end received per trip
        (mean over the case's trips; pseudo-case "all" = every trip) and guide_disc0 / guide_disc1 = the same
        discounted to the trip's start (what the gamma-discounted return sees)."""
        wp, ok = info["waypoint"], info["outcome"] == "success"
        h0, h1 = wp["hit"]
        cases = [wp["case"]]
        if "learner_end" in info and wp["case"] in ("end0", "end1"):
            cases.append("us" if wp["case"] == f"end{info['learner_end']}" else "partner")
        for c in (["all", *cases] if "guide" in wp else []):  # --waypoint-guide: guidance received per end per trip
            for end in (0, 1):
                self.wp[f"{c}|guide{end}"] += wp["guide"][end]
                self.wp[f"{c}|guide_disc{end}"] += wp.get("guide_disc", (0.0, 0.0))[end]
        if "guide" in wp:
            self.wp["all|n"] += 1
        for c in cases:
            w = self.wp
            w[f"{c}|n"] += 1
            w[f"{c}|success"] += ok
            w[f"{c}|probe_hit"] += wp["probe_hit"]
            if wp["case"] in ("end0", "end1"):
                hit = (h0, h1)[int(wp["case"][-1])]
                w[f"{c}|holder_hit"] += hit
                w[f"{c}|holder_hit_success"] += hit and ok
            elif wp["case"] == "both":
                d0, d1 = wp["hit_decision"]
                w[f"{c}|hit0"] += h0
                w[f"{c}|hit1"] += h1
                w[f"{c}|both_hit"] += h0 and h1
                w[f"{c}|neither_hit"] += not (h0 or h1)
                w[f"{c}|first0"] += h0 and (not h1 or d0 < d1)
                w[f"{c}|first1"] += h1 and (not h0 or d1 < d0)
            elif wp["case"] == "same":  # one shared spot: the ends normally hit it together
                w[f"{c}|hit0"] += h0
                w[f"{c}|hit1"] += h1
                w[f"{c}|both_hit"] += h0 and h1
                w[f"{c}|neither_hit"] += not (h0 or h1)
                w[f"{c}|both_hit_success"] += h0 and h1 and ok

    def _check_plateau(self, row) -> None:
        arm, gain, patience, window = self.plateau
        self.rows.append((row["robot_steps"], row["episodes"], row["success"]))
        recent = [r for r in self.rows if r[0] > row["robot_steps"] - window]
        episodes = sum(r[1] for r in recent)
        if not episodes or self.rows[0][0] > row["robot_steps"] - window + 1:
            return  # not a full window yet
        rate = sum(r[2] for r in recent) / episodes
        if self.armed_step is None and rate >= arm:
            self.armed_step, self.best, self.best_step = row["robot_steps"], rate, row["robot_steps"]
        elif self.armed_step is not None and rate > self.best + gain:
            self.best, self.best_step = rate, row["robot_steps"]
        if self.armed_step is not None and row["robot_steps"] - self.best_step >= patience:
            self.stop = True
            info = {"stopped_at": row["robot_steps"], "best_window_success": round(self.best, 4),
                    "best_at": self.best_step, "armed_at": self.armed_step,
                    "rule": {"arm": arm, "gain": gain, "patience": patience, "window": window}}
            (self.path.parent / "plateau.json").write_text(json.dumps(info, indent=1) + "\n")

    def _on_rollout_end(self) -> None:
        row = {
            "robot_steps": self.num_timesteps,
            "elapsed_s": round(time.time() - self.start, 1),
            "episodes": sum(self.counts.values()),
            **{k: self.counts[k] for k in ("success", "collision", "timeout", "detach", "drop")},
        }
        if self.side_told:
            row.update({"wrong_side": self.counts["wrong_side"],
                        **{k: self.told[k] for k in ("told1_n", "told1_success", "told2_n", "told2_success")}})
            self.told.clear()
        if self.wp:  # raw counts in the row; rates (with n) in progress.csv
            cases = sorted({k.split("|")[0] for k in self.wp})
            row["waypoint"] = {c: {k.split("|")[1]: v for k, v in self.wp.items() if k.split("|")[0] == c}
                               for c in cases}
            for c in cases:
                n = self.wp[f"{c}|n"]
                self.logger.record(f"waypoint/{c}_n", n)
                for k, v in row["waypoint"][c].items():
                    if k != "n":
                        self.logger.record(f"waypoint/{c}_{k}", v / n if n else float("nan"))
            self.wp.clear()
        if self.labels:
            row["scene"] = {k: [self.labels[f"{k}_n"], self.labels[f"{k}_success"]] for k in ("BLOCKED", "CLEAR")}
            n_all = self.labels["BLOCKED_n"] + self.labels["CLEAR_n"]
            self.logger.record("scene/blocked_frac", self.labels["BLOCKED_n"] / n_all)
            for k in ("BLOCKED", "CLEAR"):
                n = self.labels[f"{k}_n"]
                self.logger.record(f"scene/{k.lower()}_success", self.labels[f"{k}_success"] / n if n else float("nan"))
            self.labels.clear()
        if self.pool is not None:
            keys = [*self.pool, "mirror0", "mirror1", "end0", "end1"]
            row["pool"] = {k: [self.by_partner[f"{k}_n"], self.by_partner[f"{k}_success"]] for k in keys}
            self.logger.record("pool/success", row["success"] / row["episodes"] if row["episodes"] else float("nan"))
            for k in keys:
                n = self.by_partner[f"{k}_n"]
                self.logger.record(f"pool/success_{k}", self.by_partner[f"{k}_success"] / n if n else float("nan"))
            self.by_partner.clear()
        with self.path.open("a") as f:
            f.write(json.dumps(row) + "\n")
        self.counts.clear()
        if self.plateau:
            self._check_plateau(row)


SIDE_NAMES = {1: "left", -1: "right"}  # waypoint side (+1 left of travel) -> onepost.passing_side names


def waypoint_trip(w: dict, label: str, outcome: str, passing_side: str | None) -> dict:
    """One evaluated trip's matched-waypoint record (info["waypoint"] of the trip's end): case, scene label, outcome,
    hits and hit decisions per end, each end's spot side (+1 left / -1 right of travel, 0 = no spot), the matched
    probe's side and hit, and the side the Bar passed the post (onepost.passing_side, BLOCKED clean trips only,
    else None). Enough to recompute every count of count_waypoint_trip."""
    return {"case": w["case"], "label": label, "outcome": outcome, "hit": [int(h) for h in w["hit"]],
            "hit_decision": [int(d) for d in w["hit_decision"]], "spot_sides": [int(v) for v in w["sides"]],
            "probe_side": int(w["probe_side"]), "probe_hit": int(w["probe_hit"]), "passing_side": passing_side}


def count_waypoint_trip(c: Counter, trip: dict) -> None:
    """Matched diagnostics of one trip into counter c: marginal hits (hit0, hit1, probe_hit, hit_success0/1), joint
    hits (both_hit, excl0 = only end 0, excl1, neither), first hitter (exclusive: first0 / first1 = strictly
    earlier or alone, first_same = both on one decision), and on BLOCKED trips the Bar got past cleanly (passed): passing side vs each
    holder's spot side (aligned0 / opposite0, aligned1 / opposite1) and vs the matched probe's side (probe_aligned /
    probe_opposite: the chance control in "none", and the single holder's own side in end0 / end1)."""
    (h0, h1), (d0, d1), ok = trip["hit"], trip["hit_decision"], trip["outcome"] == "success"
    c["probe_hit"] += trip["probe_hit"]
    c["hit0"] += h0
    c["hit1"] += h1
    c["hit_success0"] += h0 and ok
    c["hit_success1"] += h1 and ok
    c["both_hit"] += h0 and h1
    c["excl0"] += h0 and not h1
    c["excl1"] += h1 and not h0
    c["neither"] += not (h0 or h1)
    c["first0"] += h0 and (not h1 or d0 < d1)
    c["first1"] += h1 and (not h0 or d1 < d0)
    c["first_same"] += h0 and h1 and d0 == d1
    side = trip["passing_side"]
    if trip["label"] != "BLOCKED" or side is None:
        return
    c["passed"] += 1
    for end, s in enumerate(trip["spot_sides"]):
        if s:
            c[f"aligned{end}" if SIDE_NAMES[s] == side else f"opposite{end}"] += 1
    c["probe_aligned" if SIDE_NAMES[trip["probe_side"]] == side else "probe_opposite"] += 1


def evaluate(model, vecnorm, args, modes, scenes=16, seed=777) -> list[dict]:
    """Per mode and dock (or compass cell with --any-direction): 25 cm endpoint
    (no crash), success count, p95 of per-decision peak wrist force, and decisions
    to reach the goal."""
    task = getattr(args, "task", "openfloor")
    if task == "corridor":
        cells = [(band, None, sgs) for band, sgs in corridor_eval_scenes(scenes).items()]
    elif task == "onepost":
        cells = [(band, None, sgs) for band, sgs in onepost_eval_scenes(scenes).items()]
    elif task == "postfloor":
        cells = [(band, None, sgs) for band, sgs in postfloor_eval_scenes(scenes).items()]
    elif getattr(args, "any_direction", False):
        cells = [(name, None, sg) for name, sg in compass_cells()]
    else:
        cells = [(None, g, None) for g in (args.eval_goals or list(DOORWAY_DOCK_YS))]
    rows = []
    # --waypoint-bonus models: every scene under each case (the same matched spot: same env seed, forced case), the
    # holder's spot shown as in training (never with --waypoint-hidden: slot 6 stays 0, as in training); scored with
    # bonus 0 (hits recorded, reward unused). Cases: end0 / end1 / both / none (none = the matched chance control),
    # plus same when the run trained with it.
    wp_cases, wp_env = eval_waypoint_cases(vecnorm, args)
    if wp_cases != [None] and set(modes) != {"both"}:
        raise ValueError(f"waypoint models are evaluated with both ends informed only (eval modes {modes})")
    for mode, (cell, goal, start_goal), case in ((m, c, w) for m in modes for c in cells for w in wp_cases):
        out, ok25, forces, arrive, wpc, trips = Counter(), 0, [], [], Counter(), []
        for k in range(scenes):
            sg = start_goal[k] if isinstance(start_goal, list) else start_goal
            env = PairEnv(seed * 1000 + k, args.width, args.success_radius, 1.0,
                          goal_y=goal, info_mode=mode, start_goal=sg, task=task,
                          no_post=getattr(args, "no_post", False),
                          hold_steps=getattr(args, "hold_steps", None),
                          time_obs=getattr(args, "time_obs", False),
                          frame_history=getattr(args, "frame_history", None),
                          post_range=getattr(args, "post_range", None),
                          post_fade=getattr(args, "post_fade", 0.0) or 0.0,
                          action_hold=getattr(args, "action_hold", 1) or 1,
                          post_goal_frame=getattr(args, "post_goal_frame", False),
                          lookahead=getattr(args, "lookahead", False),
                          blank_parked=getattr(args, "blank_parked", False),
                          **({"waypoint_bonus": 0.0, "waypoint_case": case, **wp_env} if case else {}))
            obs, _ = env.reset()
            trip_scene, path = env.scene, [np.asarray(env.scene.start, float)] if case else None
            state, start = None, np.ones(2, dtype=bool)
            steps = 0
            while True:
                norm = vecnorm.normalize_obs(obs)
                if args.recurrent:
                    action, state = model.predict(
                        norm, state=state, episode_start=start, deterministic=True
                    )
                    start = np.zeros(2, dtype=bool)
                else:
                    action, _ = model.predict(norm, deterministic=True)
                obs, _, term, trunc, info = env.step(action)
                steps += 1
                if path is not None:
                    path.append(np.asarray(env.last_bar_xy, float))
                if term or trunc:
                    break
            xy, outcome = env.last_bar_xy, info["outcome"]
            out[outcome] += 1
            gx, gy = env.lane.env.goal_center
            dist = float(np.hypot(xy[0] - gx, xy[1] - gy))
            if outcome not in FAILURES and dist <= 0.25:
                ok25 += 1
            if outcome == "success":
                arrive.append(steps)
            forces.append(float(np.percentile(env.step_forces, 95)))
            if case:  # per-trip record (all matched diagnostics can be recomputed from these) and counts
                passing = (onepost.passing_side(trip_scene, np.asarray(path))
                           if cell == "BLOCKED" and outcome not in FAILURES else None)
                trips.append({"k": k, **waypoint_trip(info["waypoint"], cell, outcome, passing)})
                count_waypoint_trip(wpc, trips[-1])
        rows.append({
            "mode": mode, "goal_y": goal, **({"cell": cell} if cell else {}), "trials": scenes, "ok25": ok25, **out,
            **({"waypoint_case": case, "waypoint": dict(wpc), **{k: True for k, v in wp_env.items() if v},
                "trips": trips} if case else {}),
            "p95_wrist_force_n": float(np.mean(forces)),
            "mean_decisions_to_dock": float(np.mean(arrive)) if arrive else None,
        })
    return rows


POST_RANGE_FILE = "post_range.json"  # legacy sidecar (2ce6c8a only); now cross-checked, never written
POST_RANGE_VERSION = 2
GSDE_LOG_STD_INIT = -2.3  # 1: "half" geometry, hard edge (OPq8_rng runs); 2: "footprint" geometry + optional fade


def set_post_range(venv, post_range: float | None, fade: float = 0.0) -> None:
    """Record the post-sensing range (and fade) inside the observation normalizer (VecNormalize pickles these
    attributes), so every final and periodic vecnormalize file carries it."""
    venv.post_range = None if post_range is None else float(post_range)
    venv.post_fade = float(fade or 0.0)
    venv.post_range_version = POST_RANGE_VERSION


ACTION_HOLD_VERSION = 1


def set_action_hold(venv, hold: int) -> None:
    """Record --action-hold inside the normalizer, so evaluators replay with the same control rate."""
    venv.action_hold = int(hold)
    venv.action_hold_version = ACTION_HOLD_VERSION


def vecnorm_action_hold(venv) -> int:
    d = vars(venv)
    if d.get("action_hold_version") not in (None, ACTION_HOLD_VERSION):
        raise ValueError(f"action_hold_version {d.get('action_hold_version')} is not understood")
    return int(d.get("action_hold", 1))


OBS_FEATURES_VERSION = 1


def set_obs_features(venv, post_goal_frame: bool, lookahead: bool) -> None:
    """Record --post-goal-frame / --lookahead inside the normalizer (pickled with every final and periodic
    vecnormalize file), so evaluators build the same inputs and a resume cannot drop or add them."""
    venv.obs_features = {"post_goal_frame": bool(post_goal_frame), "lookahead": bool(lookahead)}
    venv.obs_features_version = OBS_FEATURES_VERSION


def set_task(venv, task: str) -> None:
    """Record the training task inside the normalizer, so evaluators can refuse a model on the wrong floor (models
    saved before this read as None = unknown, treated as legacy One-Post / corridor)."""
    venv.task = str(task)


def vecnorm_task(venv) -> str | None:
    return vars(venv).get("task")


def saved_waypoint(run_dir: Path) -> bool:
    """True if a saved run's normalizer records --waypoint-bonus."""
    import pickle

    with open(Path(run_dir) / "vecnormalize.pkl", "rb") as f:
        return vecnorm_waypoint(pickle.load(f)) is not None


def set_waypoint(venv, bonus: float, shares, hidden: bool = False, pay_on: str = waypoint.PAY_ON,
                 guide: float | None = None, done_flag: bool = False, shared: bool = False) -> None:
    """--waypoint-bonus: record it inside the normalizer (pickled with every vecnormalize file, so loaders know the
    robot reads waypoint slot 6, or with --waypoint-hidden that slot 6 was always 0) and pin slot 6 at mean 0 /
    variance 1 (cocarry.waypoint.pin_normalizer). Call after any mirror normalizer (the pin wraps it). shares: the
    5 numbers in waypoint.CASES order (models saved before "same" existed record 4). pay_on / guide / shared:
    training reward only (recorded for the record); done_flag changes the input (slot-6 entry 103), so evaluators
    read it from here."""
    venv.waypoint = {"bonus": float(bonus), "shares": [float(x) for x in waypoint.validate_shares(shares)],
                     "cases": list(waypoint.CASES), "pay_on": str(pay_on), "hidden": bool(hidden),
                     "guide": None if not guide else float(guide), "done_flag": bool(done_flag),
                     "shared": bool(shared), "frames": WAYPOINT_FRAMES}
    if venv.norm_obs:
        waypoint.pin_normalizer(venv)


def vecnorm_waypoint(venv) -> dict | None:
    """The --waypoint-bonus record of a loaded normalizer ({"bonus", "shares", "pay_on", "hidden", "cases", "guide",
    "done_flag", "shared"}; older files lack the later keys (= off)), None for models without it."""
    return vars(venv).get("waypoint")


def waypoint_hidden(record: dict | None) -> bool:
    """True if a --waypoint-bonus record says the robot never saw its spot (--waypoint-hidden: slot 6 always 0)."""
    return bool(record and record.get("hidden", False))


WAYPOINT_FRAMES = "all"  # slot 6 in every frame of the (rebuilt) history: the layout Seat builds in the evaluators


def waypoint_legacy_layout(record: dict | None, post_goal_frame: bool, lookahead: bool, action_hold: int,
                           frame_history: int) -> bool:
    """True for a model trained before review finding 5 (Dec 17) that saw slot 6 in its NEWEST frame only: a visible
    waypoint record without "frames", and none of the options that rebuilt the history anyway (--post-goal-frame,
    --lookahead, --action-hold > 1, a --frame-history other than 4). The inference is exact (those options are
    recorded in the normaliser); sb3_stranger_eval.load marks such a model (agent.waypoint_newest_only) and Seat
    clears slot 6 in its older frames, so it sees what it saw in training. (Every Post Floor waypoint run so far used
    --post-goal-frame: not legacy.)"""
    if not record or record.get("hidden", False) or "frames" in record:
        return False
    return not (post_goal_frame or lookahead or int(action_hold) > 1 or int(frame_history) != HISTORY_FRAMES)


def waypoint_done_flag(record: dict | None) -> bool:
    """True if a --waypoint-bonus record says slot-6 entry 103 = 1 once the end hit its spot (--waypoint-done-flag)."""
    return bool(record and record.get("done_flag", False))


def waypoint_trained_cases(record: dict | None) -> list[str]:
    """The cases a --waypoint-bonus record trained with a share > 0 (4 shares = the original four cases)."""
    if not record:
        return []
    shares = waypoint.validate_shares(record["shares"])
    return [c for c, p in zip(waypoint.CASES, shares) if p > 0]


def eval_waypoint_cases(vecnorm, args) -> tuple[list, dict]:
    """(cases, env kwargs) for the end-of-run eval: [None], {} without the waypoint; else the four BASE_CASES ("none"
    = the matched chance control) plus "same" if the run trained with it, and the input options of the saved
    normalizer record (waypoint_hidden, waypoint_done_flag), which must agree with args (a mismatch is refused,
    never silently shown)."""
    record = vecnorm_waypoint(vecnorm) if vecnorm is not None else None
    if getattr(args, "waypoint_bonus", None) is None:
        if record is not None:
            raise ValueError("the normalizer records --waypoint-bonus but the run's args do not")
        return [None], {}
    if record is None:
        raise ValueError("--waypoint-bonus run whose normalizer has no waypoint record (set_waypoint not called)")
    env = {"waypoint_hidden": waypoint_hidden(record), "waypoint_done_flag": waypoint_done_flag(record)}
    for k, v in env.items():
        if v != bool(getattr(args, k, False)):
            raise ValueError(f"--{k.replace('_', '-')} mismatch: args {bool(getattr(args, k, False))}, saved "
                             f"normalizer {v}")
    cases = list(waypoint.BASE_CASES) + (["same"] if "same" in waypoint_trained_cases(record) else [])
    return cases, env


def vecnorm_obs_features(venv, where="") -> tuple[bool, bool]:
    """(post_goal_frame, lookahead) stored in a loaded normalizer; (False, False) for models saved before
    the features existed."""
    d = vars(venv)  # getattr on an unpickled VecNormalize recurses
    version = d.get("obs_features_version")
    if version is None:
        return False, False
    if version != OBS_FEATURES_VERSION:
        raise ValueError(f"{where}: obs_features_version {version} is not understood (expected {OBS_FEATURES_VERSION})")
    f = d.get("obs_features") or {}
    return bool(f.get("post_goal_frame", False)), bool(f.get("lookahead", False))


FEATURE_SLOTS = (("post_goal_frame", onepost.GOAL_FRAME_SLOT), ("lookahead", onepost.LOOKAHEAD_SLOT))


def check_obs_features(rows, post_goal_frame: bool, lookahead: bool, absent: bool = True) -> None:
    """Refuse observation rows (..., k * FRAME_SIZE [+ extra]) that do not match a model's features: a
    feature the model was trained with must be computed (flag 1) in every frame; with `absent`, a feature it
    was trained without must be absent (its slot all zeros, as in every PairEnv frame without the features).
    Agent._in checks only the first (callers may feed it arbitrary rows); the evaluators build PairEnv with
    exactly the features both ends were trained with (agreed_obs_features), which covers the second."""
    rows = np.asarray(rows)
    extra = rows.shape[-1] % FRAME_SIZE
    frames = rows[..., :rows.shape[-1] - extra].reshape(*rows.shape[:-1], -1, FRAME_SIZE)
    for (name, sl), on in zip(FEATURE_SLOTS, (post_goal_frame, lookahead)):
        slot = frames[..., sl]
        if on and not np.all(slot[..., 0] == 1.0):
            raise ValueError(f"the model was trained with --{name.replace('_', '-')} but the observation "
                             "lacks it (build PairEnv with it)")
        if absent and not on and np.any(slot != 0.0):
            raise ValueError(f"the observation carries --{name.replace('_', '-')} numbers the model was "
                             "not trained with")


def agreed_obs_features(agents) -> dict:
    """PairEnv keyword arguments for the features every end was trained with; ends that differ are refused."""
    found = {(bool(getattr(a, "post_goal_frame", False)), bool(getattr(a, "lookahead", False))) for a in agents}
    if len(found) != 1:
        raise ValueError(f"the ends were trained with different --post-goal-frame / --lookahead inputs {found}")
    pgf, la = found.pop()
    return {"post_goal_frame": pgf, "lookahead": la}


PARKED_SLOTS = slice(48, 66)  # obstacle slots 0-1: the two parked doorway boxes (One-Post), every frame
BLANK_PARKED_VERSION = 1


def blank_parked_slots(rows) -> np.ndarray:
    """--blank-parked: a copy of observation rows (..., k * FRAME_SIZE [+ extra]) with obstacle slots 0-1 (the
    parked doorway boxes, 48:66) set to zeros in every whole frame. Extra trailing numbers (time left) are
    untouched. The boxes sit in the same place in every One-Post scene, so they only tell the network where it
    is in the room; zeros (present flag 0 included) remove that. Zeros are mirror-invariant (the y-mirror swaps
    slots 0 and 1 and flips signs)."""
    rows = np.array(rows, np.float32, copy=True)
    extra = rows.shape[-1] % FRAME_SIZE
    body = rows[..., :rows.shape[-1] - extra]
    frames = body.reshape(*body.shape[:-1], -1, FRAME_SIZE)
    frames[..., PARKED_SLOTS] = 0.0
    rows[..., :rows.shape[-1] - extra] = frames.reshape(body.shape)
    return rows


def check_parked_present(rows) -> None:
    """Refuse env observation rows whose parked-box slots were blanked (PairEnv blank_parked=True) for a model
    trained with the boxes: a frame with walls (36:48 not all zero, so a real env frame, not a test dummy) but
    slots 0-1 all zeros (every doorway env frame has both boxes present)."""
    rows = np.asarray(rows)
    extra = rows.shape[-1] % FRAME_SIZE
    frames = rows[..., :rows.shape[-1] - extra].reshape(*rows.shape[:-1], -1, FRAME_SIZE)
    if np.any(np.any(frames[..., 36:48] != 0.0, -1) & np.all(frames[..., PARKED_SLOTS] == 0.0, -1)):
        raise ValueError("the observation has the parked boxes blanked (--blank-parked) but the model was trained "
                         "with them")


def set_blank_parked(venv, on: bool) -> None:
    """Record --blank-parked inside the normalizer (pickled with every final and periodic vecnormalize file), so
    evaluators blank the same numbers and a resume cannot drop or add the option."""
    venv.blank_parked = bool(on)
    venv.blank_parked_version = BLANK_PARKED_VERSION


def vecnorm_blank_parked(venv, where="") -> bool:
    """--blank-parked stored in a loaded normalizer; False for models saved before the option existed."""
    d = vars(venv)  # getattr on an unpickled VecNormalize recurses
    version = d.get("blank_parked_version")
    if version is None:
        return False
    if version != BLANK_PARKED_VERSION:
        raise ValueError(f"{where}: blank_parked_version {version} is not understood (expected {BLANK_PARKED_VERSION})")
    return bool(d.get("blank_parked", False))


SIDE_TOLD_VERSION = 1


def set_side_told(venv, frac: float) -> None:
    """--side-told: record the share inside the normalizer (pickled with every final and periodic vecnormalize
    file) and pin the side input (cocarry.sidetold.SIDE_INDEX, every frame) at mean 0 / variance 1, so a told
    Mover reads +-1 and an untold one exactly 0 whatever the told share so far. Call after any mirror
    normalizer (the pin wraps it)."""
    from cocarry import sidetold

    venv.side_told = float(frac)
    venv.side_told_version = SIDE_TOLD_VERSION
    if venv.norm_obs:
        sidetold.pin_normalizer(venv)


def vecnorm_side_told(venv, where="") -> float:
    """The --side-told share stored in a loaded normalizer; 0.0 for models trained without it."""
    d = vars(venv)  # getattr on an unpickled VecNormalize recurses
    version = d.get("side_told_version")
    if version is None:
        return 0.0
    if version != SIDE_TOLD_VERSION:
        raise ValueError(f"{where}: side_told_version {version} is not understood (expected {SIDE_TOLD_VERSION})")
    return float(d.get("side_told", 0.0))


def check_side_told_args(args) -> None:
    """--side-told FRAC: One-Post training with the post; scene options that move the start or redraw scenes
    (and the pass bonus, which would pay a wrong-side passage) are refused; observation normalization on (the
    side input is pinned in it); an --init-from model trained with --side-told needs the flag again."""
    frac = getattr(args, "side_told", None)
    saved = 0.0
    if args.init_from is not None and (args.init_from / "vecnormalize.pkl").is_file():
        import pickle
        with open(args.init_from / "vecnormalize.pkl", "rb") as f:
            saved = vecnorm_side_told(pickle.load(f), str(args.init_from))
    if frac is None:
        if saved:
            raise SystemExit(f"--init-from {args.init_from} was trained with --side-told {saved}; pass --side-told")
        return
    if not (np.isfinite(frac) and 0.0 < frac <= 1.0):
        raise SystemExit("--side-told must be in (0, 1]")
    bad = [flag for flag, on in (("--task other than onepost", args.task != "onepost"), ("--no-post", args.no_post),
                                 ("--near-goal-frac", args.near_goal_frac), ("--near-post-frac", args.near_post_frac),
                                 ("--post-ladder", args.post_ladder), ("--fail-replay", args.fail_replay),
                                 ("--pass-bonus", args.pass_bonus), ("--no-obs-norm", args.no_obs_norm)) if on]
    if bad:
        raise SystemExit(f"--side-told cannot be combined with {', '.join(bad)}")


CLEARANCE_BAND_VERSION = 1


def set_clearance_band(venv, band: float | None) -> None:
    """Record --clearance-band inside the normalizer (pickled with every final and periodic vecnormalize file),
    so a resume cannot silently drop or change the reward term."""
    venv.clearance_band = None if band is None else float(band)
    venv.clearance_band_version = CLEARANCE_BAND_VERSION


def saved_clearance_band(run_dir):
    """(known, band) for an init dir: known is False for runs saved before the band was recorded."""
    import pickle

    with open(Path(run_dir) / "vecnormalize.pkl", "rb") as f:
        d = vars(pickle.load(f))
    version = d.get("clearance_band_version")
    if version is None:
        return False, None
    if version != CLEARANCE_BAND_VERSION:
        raise ValueError(f"{run_dir}: clearance_band_version {version} is not understood")
    return True, d.get("clearance_band")


def vecnorm_post_sense(venv, where="") -> tuple[float | None, float, str]:
    """(range, fade, geometry) stored in a loaded normalizer; (None, 0, "footprint") for models trained
    before ranges existed. Version 1 models (OPq8_rng) keep the geometry they were trained with ("half")."""
    d = vars(venv)  # getattr on an unpickled VecNormalize recurses
    version = d.get("post_range_version")
    if version is None:
        return None, 0.0, "footprint"
    if version == 1:
        return d.get("post_range"), 0.0, "half"
    if version != POST_RANGE_VERSION:
        raise ValueError(f"{where}: post_range_version {version} is not understood (expected 1 or {POST_RANGE_VERSION})")
    return d.get("post_range"), float(d.get("post_fade", 0.0)), "footprint"


def vecnorm_post_range(venv, where="") -> float | None:
    """The range stored in a loaded normalizer; None for models trained before ranges existed."""
    return vecnorm_post_sense(venv, where)[0]


def check_sidecar(run_dir, intrinsic: float | None) -> None:
    """A legacy post_range.json must agree with the range stored in the normalizer."""
    f = Path(run_dir) / POST_RANGE_FILE
    if f.is_file():
        side = float(json.loads(f.read_text())["post_range"])
        if side != intrinsic:
            raise ValueError(f"{f}: sidecar range {side} disagrees with the normalizer's {intrinsic}")


def saved_post_sense(run_dir) -> tuple[float | None, float, str]:
    """(range, fade, geometry) an init dir (model.zip + vecnormalize.pkl) was trained with, read from its
    normalizer and cross-checked against any legacy sidecar."""
    import pickle

    with open(Path(run_dir) / "vecnormalize.pkl", "rb") as f:
        sense = vecnorm_post_sense(pickle.load(f), str(run_dir))
    check_sidecar(run_dir, sense[0])
    return sense


def saved_post_range(run_dir) -> float | None:
    return saved_post_sense(run_dir)[0]


def refuse_post_range(venv, tool: str, run_dir) -> None:
    """For tools that call model.predict on raw observations (no Agent masking path). Refuses range models,
    including the pre-fix format whose range lived only in a post_range.json sidecar (2ce6c8a, OP-31)."""
    if venv is not None and vecnorm_action_hold(venv) != 1:
        raise SystemExit(f"{tool}: this model was trained with --action-hold; use onepost_eval / "
                         "sb3_stranger_eval.load instead")
    if (Path(run_dir) / POST_RANGE_FILE).exists() or (venv is not None and vecnorm_post_range(venv) is not None):
        raise SystemExit(f"{tool}: this model was trained with --post-range; use onepost_eval / "
                         "sb3_stranger_eval.load (they apply the mask) instead")
    if venv is not None and vecnorm_blank_parked(venv):
        raise SystemExit(f"{tool}: this model was trained with --blank-parked; use onepost_eval / "
                         "sb3_stranger_eval.load (they blank the parked boxes) instead")
    if venv is not None and any(vecnorm_obs_features(venv)):
        raise SystemExit(f"{tool}: this model was trained with --post-goal-frame / --lookahead; use onepost_eval / "
                         "sb3_stranger_eval.load instead")


def saved_symmetric(zip_) -> bool:
    """True if a saved SB3 model uses sb3_symmetric's mirror-equivariant policy (as on dev/openfloor)."""
    with zipfile.ZipFile(zip_) as z:
        return "SymmetricActorCriticPolicy" in z.read("data").decode("utf-8", "replace")


def check_symmetric_args(args) -> None:
    """--symmetric on this branch: plain PPO; observation = whole 120-number frames (no time left);
    no post-input refit/reinit (they would change the normalizer or weights outside the mirror pair);
    observation normalization on (sb3_symmetric keeps its statistics mirror-consistent; --no-obs-norm
    crashes there, as reproduced on dev/openfloor);
    with --init-from the saved policy must be symmetric too.
    --post-goal-frame is allowed: its slot (along, signed lateral) is mirror-exact under _MIRROR_SIGN
    (tests/carry3d/test_sym_goalframe.py). --lookahead stays refused (not yet cleared for training)."""
    if args.init_from is not None and not (args.init_from / "model.zip").is_file():
        raise SystemExit(f"--init-from {args.init_from}: no model.zip there")
    if not args.symmetric:
        if args.init_from is not None and saved_symmetric(args.init_from / "model.zip"):
            raise SystemExit(f"--init-from {args.init_from} holds a symmetric policy; add --symmetric to match it")
        return
    bad = [flag for flag, on in (("--recurrent", args.recurrent), ("--time-obs", args.time_obs),
                                 ("--refit-post-obs", args.refit_post_obs is not None),
                                 ("--reinit-post-weights", args.reinit_post_weights),
                                 ("--no-obs-norm", args.no_obs_norm),
                                 ("--lookahead", getattr(args, "lookahead", False))) if on]
    if bad:
        raise SystemExit(f"--symmetric cannot be combined with {', '.join(bad)}")
    if args.init_from is not None and not saved_symmetric(args.init_from / "model.zip"):
        raise SystemExit(f"--init-from {args.init_from} holds a non-symmetric policy; drop --symmetric to match it")


def init_load_kwargs(args) -> dict:
    """Keyword overrides for Algo.load with --init-from: only a --batch-size actually given."""
    return {} if args.batch_size is None else {"batch_size": args.batch_size}


def warm_settings_diff(model, args) -> dict:
    """--init-from: {setting: (given, loaded)} for every PPO setting that differs from the loaded
    model. With --set-ent-coef the given entropy bonus is applied to the model first."""
    if args.set_ent_coef and args.ent_coef != model.ent_coef:
        print(f"--set-ent-coef: entropy bonus {model.ent_coef} -> {args.ent_coef}", flush=True)
        model.ent_coef = args.ent_coef
    loaded = {"gamma": model.gamma, "n_steps": model.n_steps,
              "ent_coef": model.ent_coef, "target_kl": model.target_kl}
    given = {"gamma": args.gamma, "n_steps": args.n_steps,
             "ent_coef": args.ent_coef, "target_kl": args.target_kl}
    return {k: (given[k], loaded[k]) for k in loaded if given[k] != loaded[k]}


def reset_action_std(model, std):
    """Set the policy's action std to `std` and drop the optimizer's Adam moments for it
    (they describe the old parameter's gradients). Returns the old std list."""
    import torch as _torch

    old = _torch.exp(model.policy.log_std.data).tolist()
    model.policy.log_std.data.fill_(float(np.log(std)))
    model.policy.optimizer.state.pop(model.policy.log_std, None)
    return old


POST_SLOT = slice(66, 75)  # obstacle slot 2 (the One-Post post) in each 120-value frame


def post_edge_distance(frames: np.ndarray, geometry: str = "footprint") -> np.ndarray:
    """Per 120-number frame: distance (m) from the post's edge to a segment, from the frame's own numbers
    (own Mover xy at 0:2, post xy at 68:70 and radius at 70, relative to the Bar centre in the Bar frame,
    / POSITION_SCALE). frames: (..., FRAME_SIZE).
    geometry "footprint" (post-range version 2): the segment from the own Mover to its reflection through the
    Bar centre, i.e. the whole carried Bar between both Movers, the same for both robots. The partner slot
    (7:14) is all zeros in the real per-robot observation (OP-32), so it cannot be read from there.
    geometry "half" (version 1, OPq8_rng runs): own Mover to the 7:9 slot, which is the Bar centre in practice."""
    if geometry not in ("footprint", "half"):
        raise ValueError(f"unknown post-range geometry {geometry!r}")
    a = frames[..., 0:2]
    b = -a if geometry == "footprint" else frames[..., 7:9]
    p, r = frames[..., 68:70], frames[..., 70]
    ab = b - a
    t = np.clip(np.sum((p - a) * ab, -1) / np.maximum(np.sum(ab * ab, -1), 1e-12), 0.0, 1.0)
    near = a + t[..., None] * ab
    return (np.linalg.norm(p - near, axis=-1) - r) * POSITION_SCALE


def post_visibility(distance: np.ndarray, post_range: float, fade: float = 0.0) -> np.ndarray:
    """Weight of the post slot: 1 when the post edge is close, 0 when far. fade 0 = hard edge at post_range
    (seen when distance <= post_range); fade > 0 = smooth cosine from 1 at post_range - fade/2 to 0 at
    post_range + fade/2."""
    if fade <= 0:
        return (distance <= post_range).astype(np.float32)
    x = np.clip((distance - (post_range - fade / 2)) / fade, 0.0, 1.0)
    return (0.5 * (1.0 + np.cos(np.pi * x))).astype(np.float32)


def mask_far_post(rows: np.ndarray, post_range: float | None, fade: float = 0.0,
                  geometry: str = "footprint") -> np.ndarray:
    """Limited-range post sensing: in every whole frame of `rows` (..., k * FRAME_SIZE [+ extra]) whose
    post edge is farther than `post_range` m from the Mover-Mover segment, set the post slot to zeros
    (a fixed 'nothing in range' value, present = 0). Extra trailing numbers (time left) are untouched.
    Mirror-invariant: the distance does not change under the y-mirror. None = no mask (a copy)."""
    rows = np.array(rows, np.float32, copy=True)
    if post_range is None:
        return rows
    extra = rows.shape[-1] % FRAME_SIZE
    body = rows[..., :rows.shape[-1] - extra]
    frames = body.reshape(*body.shape[:-1], -1, FRAME_SIZE)
    w = post_visibility(post_edge_distance(frames, geometry), post_range, fade)
    frames[..., POST_SLOT] *= w[..., None]  # far: the whole slot (present flag included) goes to 0
    rows[..., :rows.shape[-1] - extra] = frames.reshape(body.shape)
    return rows


def post_obs_index(width: int) -> np.ndarray:
    """Indices of the post slot's 9 values in every frame of a width-wide observation row."""
    frames = width // FRAME_SIZE
    return np.concatenate([np.arange(f * FRAME_SIZE, (f + 1) * FRAME_SIZE)[POST_SLOT]
                           for f in range(frames)])


# per post-slot value [present, circle, x, y, radius, hx, hy, cos, sin] (raw units, POSITION_SCALE 5 m):
# smallest std a re-fit may give a value that varies (x, y: 0.5 m; radius: the std of the uniform
# 0.25-0.45 m draw, 0.0115). Values that never vary in the sample keep the old scale (OP-21).
POST_FLOOR_STD = np.array([0.0, 0.0, 0.5 / POSITION_SCALE, 0.5 / POSITION_SCALE,
                           (onepost.POST_RADIUS[1] - onepost.POST_RADIUS[0]) / POSITION_SCALE / np.sqrt(12),
                           0.0, 0.0, 0.0, 0.0])


def refit_stats(raw, old_var, floor_std):
    """New (mean, var) per column from calibration samples `raw` (n, k): a column with no variation
    keeps `old_var`; then every column is raised to at least floor_std**2 (a floor of 0 leaves
    structurally invariant values on their old scale)."""
    mean, var = raw.mean(axis=0), raw.var(axis=0)
    var = np.where(var < 1e-12, old_var, var)
    return mean, np.maximum(var, np.asarray(floor_std) ** 2)


def refit_obs_entries(venv, model, calib, steps: int, index, floor_std, scene_col: int,
                      min_scenes: int = 20) -> dict:
    """Re-measure the observation scaler's mean and variance for `index` only (OP-20..22).
    The loaded feed-forward policy acts stochastically for `steps` vector steps in `calib`, a separate
    raw (unnormalized) vector env with its own seeds, so the training env's scene stream is untouched;
    the torch and numpy global random states are restored afterwards. The scaler is not updated while
    sampling. Raises if fewer than `min_scenes` distinct values of column `scene_col` (of `index`) were
    seen. Other entries, the count and the reward scaler are untouched."""
    if getattr(model.policy, "lstm_actor", None) is not None:
        raise ValueError("refit_obs_entries supports feed-forward policies only")
    index = np.asarray(index)
    torch_state, np_state = torch.get_rng_state(), np.random.get_state()
    obs, raws = calib.reset(), []
    raws.append(obs[:, index])
    for _ in range(steps):
        action, _ = model.predict(venv.normalize_obs(obs), deterministic=False)
        obs, _, _, _ = calib.step(action)
        raws.append(obs[:, index])
    torch.set_rng_state(torch_state)
    np.random.set_state(np_state)
    raw = np.concatenate(raws)
    scenes = len(np.unique(np.round(raw[:, scene_col], 6)))
    if scenes < min_scenes:
        raise ValueError(f"calibration saw {scenes} distinct posts (< {min_scenes}); use more STEPS")
    old = np.sqrt(venv.obs_rms.var[index]).copy()
    mean, var = refit_stats(raw, venv.obs_rms.var[index], floor_std)
    venv.obs_rms.mean[index], venv.obs_rms.var[index] = mean, var
    z = (raw - mean) / np.sqrt(var + venv.epsilon)
    return {"old_std": old, "new_std": np.sqrt(var), "samples": len(raw), "scenes": scenes,
            "clipped_frac": float(np.mean(np.abs(z) >= venv.clip_obs))}


def reinit_input_columns(model, index, seed: int = 0) -> dict:
    """Re-draw the first-layer weights that read the inputs `index`, in both the actor and the critic
    network (feed-forward MlpPolicy), from N(0, s^2), where s is the std of that layer's other input
    weights; biases and other columns are untouched. The optimizer's Adam moments for those columns
    are zeroed (other columns keep theirs). Returns the old and new column stds per network."""
    index = torch.as_tensor(np.asarray(index), dtype=torch.long)
    gen = torch.Generator().manual_seed(seed)
    out = {}
    for name in ("policy_net", "value_net"):
        layer = getattr(model.policy.mlp_extractor, name)[0]
        w = layer.weight
        keep = torch.ones(w.shape[1], dtype=torch.bool)
        keep[index] = False
        with torch.no_grad():
            s = float(w[:, keep].std())
            old = float(w[:, index].std())
            w[:, index] = torch.randn(w.shape[0], len(index), generator=gen) * s
            new = float(w[:, index].std())
        state = model.policy.optimizer.state.get(w)
        if state:
            for key in ("exp_avg", "exp_avg_sq"):
                state[key][:, index] = 0.0
        out[name] = (old, new, s)
    return out


def lr_schedule(lr_decay: bool, lr: float = 3e-4):
    """lr (default 3e-4), or linear decay to 0; clamped at 0 because SB3's last rollout can overshoot the
    budget and pass a negative progress_remaining."""
    return (lambda left: lr * max(0.0, left)) if lr_decay else lr


KL_LR_RANGE = (1e-5, 1e-3)  # --kl-adaptive: the learning rate stays inside this range


def kl_adapt(lr: float, kl: float, target: float) -> float:
    """KL-following learning rate (as in legged-robot PPO code): divide by 1.5 when the last update's
    approx KL passed 2 x target, multiply by 1.5 when it stayed under target / 2, clamped to KL_LR_RANGE."""
    if kl > 2.0 * target:
        lr /= 1.5
    elif kl < 0.5 * target:
        lr *= 1.5
    return float(min(KL_LR_RANGE[1], max(KL_LR_RANGE[0], lr)))


class KLAdaptiveLR(BaseCallback):
    """--kl-adaptive TARGET: before each rollout, move the learning rate by kl_adapt from the KL of the
    update just made (SB3 keeps train/approx_kl in the logger until the next dump, which comes after the
    rollout). The rate in use is logged as kl_adaptive/lr."""

    def __init__(self, target: float, lr: float):
        super().__init__()
        self.target, self.lr = float(target), float(lr)

    def _on_rollout_start(self) -> None:
        kl = self.model.logger.name_to_value.get("train/approx_kl")
        if kl is not None and np.isfinite(kl):
            self.lr = kl_adapt(self.lr, float(kl), self.target)
        lr = self.lr
        self.model.lr_schedule = lambda _left: lr
        self.logger.record("kl_adaptive/lr", lr)

    def _on_step(self) -> bool:
        return True


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--robot-steps", type=int, default=12_000_000)
    parser.add_argument("--lanes", type=int, default=16)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--width", type=float, default=4.8)
    parser.add_argument("--success-radius", type=float, default=0.25)
    parser.add_argument("--both-informed-frac", type=float, default=1.0)
    parser.add_argument("--init-from", type=Path)
    parser.add_argument("--recurrent", action="store_true")
    parser.add_argument("--random-goal", action="store_true",
                        help="requested y drawn uniformly in [-0.9, 0.9] each episode")
    parser.add_argument("--eval-goals", type=float, nargs="+")
    parser.add_argument("--no-obs-norm", action="store_true",
                        help="ablation: no observation normalization (rewards still normalized)")
    parser.add_argument("--n-steps", type=int, default=512,
                        help="steps per Mover-environment per update (x32 = samples)")
    parser.add_argument("--batch-size", type=int,
                        help="minibatch size (default 2048 for a fresh run; with --init-from, the loaded model's unless given)")
    parser.add_argument("--checkpoint-every", type=int, default=1_000_000,
                        help="save model + normalization every this many Mover-steps (0 = off)")
    parser.add_argument("--eval-modes", nargs="+",
                        default=["both", "informed_minus", "informed_plus", "both_blind"])
    parser.add_argument("--eval-scenes", type=int, default=16)
    parser.add_argument("--task", choices=["openfloor", *POST_TASKS], default="openfloor",
                        help="onepost = One-Post Floor (src/cocarry/onepost.py): 8 x 8 m walls, one round "
                             "post (BLOCKED/CLEAR half each), 2 s hold, 32 s limit; corridor = 8 x 2.2 m corridor "
                             "(src/cocarry/corridor.py), one post near the centre line, start and goal in opposite "
                             "end zones, east- and west-bound trips 50/50, all BLOCKED; same hold, limit and options "
                             "as onepost except the scene-mix ones (--blocked-share, --near-goal-frac, --near-post-frac, "
                             "--post-ladder, --fail-replay, --post-radius-max)")
    parser.add_argument("--in-process", action="store_true",
                        help="run all lanes in this process (DummyVecEnv) instead of one subprocess per lane; "
                             "same lanes and seeds (for single-process machines)")
    parser.add_argument("--pickle-pipes", action="store_true",
                        help="lane subprocesses talk through SB3's pickled pipes instead of the shared-memory step "
                             "(scripts/carry3d/shm_vec_env.py); the training data are identical either way")
    parser.add_argument("--hold-steps", type=int,
                        help="with --task onepost: goal hold in 20 ms physics Steps (default 100 = 2 s)")
    parser.add_argument("--route-progress", action="store_true",
                        help="with --task onepost: progress measured along the shortest route around "
                             "the post (default: straight line)")
    parser.add_argument("--trip-progress", action="store_true",
                        help="with --task onepost: progress = fraction of this trip's route done "
                             "(every trip worth the same; no dead zone beyond 4.5 m)")
    parser.add_argument("--gamma", type=float, default=0.995,
                        help="discount per decision (also used by the reward normalizer)")
    parser.add_argument("--collision-cost", type=float, default=5.0,
                        help="with --task onepost: penalty for a crash (default 5). Values below the "
                             "worst-case step cost of a full episode (800 x 0.005 = 4) make crashing "
                             "cheaper than timing out (lesson 0055) and are refused unless "
                             "--allow-cheap-crash")
    parser.add_argument("--allow-cheap-crash", action="store_true",
                        help="diagnostic only: allow --collision-cost below the timeout step cost")
    parser.add_argument("--clearance-band", type=float,
                        help="with --task onepost: clearance term, separate from progress: each of the "
                             "two Mover bodies and the Bar box closer than this many metres to the post "
                             "or to a wall has a closeness of up to 1, charged as 2 x its change, so up to 2 points "
                             "per term and 12 over the 6 terms (next to the +15 success bonus); refunded "
                             "when it moves away; a success, collision, detach or drop step neither charges nor "
                             "refunds it, but a timeout step still pays its last change (default off). An "
                             "undiscounted reward term, not policy-invariant shaping")
    parser.add_argument("--time-obs", action="store_true",
                        help="with --task onepost: each Mover also sees the fraction of the time limit "
                             "left (models trained with it need it at evaluation too)")
    parser.add_argument("--soft-contact-cost", type=float,
                        help="with --task onepost, training only: a touch costs this per decision "
                             "instead of ending the episode (sustained penetration still ends it as a "
                             "collision); evaluation stays strict")
    parser.add_argument("--frame-history", type=int,
                        help=f"each Mover sees its last N decision frames (0.04 s each) instead of "
                             f"{HISTORY_FRAMES}; e.g. 24 = about one second (default: {HISTORY_FRAMES})")
    parser.add_argument("--refit-post-obs", type=int, metavar="STEPS",
                        help="with --init-from and --task onepost: before training, re-measure the loaded "
                             "input scaler for the post's 9 inputs (every frame) from STEPS vector steps of "
                             "the loaded policy on post scenes; other inputs and the reward scaler unchanged")
    parser.add_argument("--reinit-post-weights", action="store_true",
                        help="with --init-from and --task onepost (feed-forward): re-draw the actor's and "
                             "critic's first-layer weights on the post's inputs (every frame) at the scale "
                             "of the other inputs' weights, and zero their Adam moments")
    parser.add_argument("--blocked-share", type=float,
                        help="with --task onepost, training only: share of BLOCKED training scenes "
                             "(default 0.5); the test mix is unchanged")
    parser.add_argument("--blocked-share-ramp", type=int, metavar="STEPS",
                        help="with --blocked-share: move the share linearly to --blocked-share-final over STEPS "
                             "robot-steps")
    parser.add_argument("--blocked-share-final", type=float, default=0.5,
                        help="with --blocked-share-ramp: the share the ramp ends at (default 0.5)")
    parser.add_argument("--post-radius-max", type=float, metavar="R",
                        help="with --task onepost, training only: practice post radius uniform in "
                             f"[{onepost.POST_RADIUS[0]}, R] instead of {onepost.POST_RADIUS} m (R up to "
                             f"{PRACTICE_RADIUS_CAP}); the test scenes are unchanged")
    parser.add_argument("--near-goal-frac", type=float, default=0.0,
                        help="with --task onepost, training only: share of tries that start 0.8-1.5 m "
                             "from the goal (same goal and post; finish practice)")
    parser.add_argument("--near-goal-fade", type=int,
                        help="robot-steps over which --near-goal-frac fades linearly to 0 (default: constant)")
    parser.add_argument("--start-yaw-full", action="store_true",
                        help="with --task onepost, training only: start angle uniform in [-90, 90) degrees "
                             "(the Bar is the same after a half turn) instead of within 5 degrees; eval unchanged")
    parser.add_argument("--near-post-frac", type=float, default=0.0,
                        help="with --task onepost, training only: share of BLOCKED tries that start 0.6-1.5 m "
                             "before the post (+-0.3 m sideways, random yaw), fading to 0 over --near-post-fade")
    parser.add_argument("--near-post-fade", type=int, default=4_000_000,
                        help="robot-steps over which --near-post-frac fades to 0 (default 4M)")
    parser.add_argument("--post-ladder", action="store_true",
                        help="with --task onepost, training only: BLOCKED-only training scenes whose post radius "
                             f"climbs a ladder of {onepost.LADDER_RUNGS} rungs from {onepost.LADDER_THIN} m to the "
                             f"normal {onepost.POST_RADIUS} m; a rung goes up once the last --ladder-window episodes "
                             "drawn at it (all lanes together) succeed at >= 80%%. Thin posts keep a sideways offset "
                             "in normal metres, capped so a straight lengthwise carry still hits them")
    parser.add_argument("--ladder-window", type=int, default=200, metavar="N",
                        help="with --post-ladder: episodes in the shared success window (default 200)")
    parser.add_argument("--fail-replay", type=float, default=0.0, metavar="P",
                        help="with --task onepost, training only: BLOCKED training scenes that ended in a collision "
                             "before passing the post are redrawn (same start, yaw, goal, post) with probability P "
                             f"at later resets of the same lane until a try passes them; up to {FAIL_REPLAY_CAP} "
                             "per lane")
    parser.add_argument("--init-std", type=float,
                        help="with --init-from: reset the policy's action spread to this standard "
                             "deviation (linear, > 0; stored as log); its optimizer moments are cleared")
    parser.add_argument("--timeout-terminal", action="store_true",
                        help="treat the time limit as a real end (no value bootstrap after it); "
                             "default: a timeout is a cut-short episode and the value is bootstrapped")
    parser.add_argument("--discounted-shaping", action="store_true",
                        help="with --task onepost: progress shaping 2*(gamma*next - current) with zero terminal potential "
                             "(policy-invariant); default: legacy undiscounted shaping")
    parser.add_argument("--ent-coef", type=float, default=0.0,
                        help="PPO entropy bonus (default 0). With --init-from a value different from the "
                             "loaded model's is refused unless --set-ent-coef")
    parser.add_argument("--post-range", type=float, metavar="M",
                        help="with --task onepost: the post is sensed only while its edge is within M metres of "
                             "the carried Bar (the segment from the own Mover through the Bar centre to the other "
                             "end, the same for both robots); beyond that its 9 inputs read zeros. Stored inside "
                             "every saved vecnormalize file, so evaluators apply the same mask")
    parser.add_argument("--post-fade", type=float, default=0.0, metavar="W",
                        help="with --post-range: instead of a hard edge, the post inputs fade smoothly (cosine) "
                             "from full at M - W/2 to zero at M + W/2 (default 0 = hard edge)")
    parser.add_argument("--action-hold", type=int, default=1, metavar="K",
                        help="with --task onepost: apply each policy action for K env decisions (25/K Hz control); "
                             "rewards are summed over the hold, the history spans the last 4 policy steps, and "
                             "--robot-steps / --n-steps / ramps count policy steps. Stored in every vecnormalize file")
    parser.add_argument("--post-goal-frame", action="store_true",
                        help="with --task onepost: each frame also carries the post in the Bar-to-goal frame (origin "
                             "the Bar centre, x toward the goal the Mover sees): along, signed lateral offset from the "
                             "Bar-centre-to-goal line, radius (/5 m), in spare obstacle slot 3 (75:84); 0 when the "
                             "goal is hidden. Stored in every vecnormalize file")
    parser.add_argument("--lookahead", action="store_true",
                        help="with --task onepost: each frame also carries the clearance gaps to the post edge of the "
                             "own Mover, the partner Mover and the Bar centre if the Bar's current planar velocity and "
                             "yaw rate (telemetry) continued for 0.5 s and 1.0 s (/5 m), in spare obstacle slot 4 "
                             "(84:93). An input only, not a cost. Stored in every vecnormalize file")
    parser.add_argument("--blank-parked", action="store_true",
                        help="with --task onepost: obstacle slots 0-1 (48:66, the two parked doorway boxes, the same in "
                             "every scene) are zeros in every frame, so they cannot tell the network where it is in "
                             "the room. Stored in every vecnormalize file; evaluators (sb3_stranger_eval.load, "
                             "onepost_eval) blank them for such a model")
    parser.add_argument("--side-told", type=float, metavar="FRAC",
                        help="with --task onepost: in a BLOCKED training scene, with probability FRAC a play z (pass "
                             "the post left / right, seen from start to goal) is told to one Mover (75%%) or both "
                             "(25%%) in a spare input (cocarry.sidetold); route shaping follows side z and passing on "
                             "the other side ends the episode as wrong_side (cost: the time left, as a timeout). "
                             "Stored in every vecnormalize file")
    parser.add_argument("--mirror-aug", action="store_true",
                        help="with --task onepost: left/right mirror augmentation of the PPO data (sb3_mirror_aug.py, "
                             "Mittal et al. 2024 PPO-DA): every minibatch also carries the mirrored copy of each "
                             "sample (same advantage and return; old log-prob of the mirrored action recomputed once "
                             "per rollout with the pre-update policy); observation statistics kept mirror-consistent. "
                             "Training only (the saved model is a plain PPO model)")
    parser.add_argument("--use-sde", action="store_true",
                        help="SB3 generalized state-dependent exploration (gSDE) instead of independent "
                             "per-step Gaussian noise")
    parser.add_argument("--sde-sample-freq", type=int, default=-1,
                        help="with --use-sde: draw new noise weights every N decisions (-1 = once per rollout)")
    parser.add_argument("--waypoint-bonus", type=float, metavar="B",
                        help="private waypoint (Post Floor plan stage 3, cocarry.waypoint): per trip a spot beside the "
                             "post for end 0 / end 1 / both (opposite sides) / nobody; a holder sees it in obstacle slot 6 "
                             "and earns B (private reward, paid at the trip's success) if the Bar centre passed within "
                             "0.4 m of it")
    parser.add_argument("--waypoint-shares", nargs="+", metavar="SHARE",
                        help="case shares with --waypoint-bonus: 4 numbers END0 END1 BOTH NONE (same = 0, the old "
                             "form), 5 numbers END0 END1 BOTH NONE SAME, or case=share pairs, e.g. same=0.75 "
                             "none=0.25 (missing cases 0). Default 0.25 each for end0/end1/both/none. same = both "
                             "ends hold the same matched spot")
    parser.add_argument("--waypoint-pay", choices=["success", "hit"], default=waypoint.PAY_ON,
                        help="with --waypoint-bonus: when B is paid: at the trip's success (default) or on the hit "
                             "decision itself (one-shot, clean decisions only)")
    parser.add_argument("--waypoint-guide", type=float, metavar="K",
                        help="with --waypoint-bonus: potential-based guidance for each spot holder until its spot is "
                             "hit, F = gamma Phi' - Phi, Phi = -K x (Bar-centre distance to the spot, m), gamma = "
                             "--gamma; stopped after the hit, no terminal refund, a failure decision pays min(F, 0) "
                             "(cocarry.waypoint.BonusTracker)")
    parser.add_argument("--waypoint-done-flag", action="store_true",
                        help="with --waypoint-bonus: slot-6 entry 103 = 1 from the decision that end hit its spot on")
    parser.add_argument("--waypoint-shared", action="store_true",
                        help="with --waypoint-bonus: every waypoint payment (bonus, guidance) goes to BOTH ends")
    parser.add_argument("--waypoint-hidden", action="store_true",
                        help="with --waypoint-bonus: spots drawn, tracked, logged and paid as usual, but slot 6 is "
                             "never written (both ends read 0); same draws as without it")
    parser.add_argument("--symmetric", action="store_true",
                        help="mirror-equivariant policy (scripts/carry3d/sb3_symmetric.py): pi(M o) = M pi(o), "
                             "V(M o) = V(o) for the left/right mirror of the @mirror maps; normalizer stats "
                             "kept mirror-consistent. Plain PPO, whole frames only")
    parser.add_argument("--partner", choices=["self", "pool"], default="self",
                        help="pool = every lane is one learner next to a frozen saved partner drawn per block "
                             "(scripts/carry3d/sb3_pool.py): own normalizer and inputs, half mirrored, learner at "
                             "either Bar end; PPO sees --lanes environments, not 2 x --lanes")
    parser.add_argument("--partner-specs", nargs="+", metavar="SPEC",
                        help="with --partner pool: frozen partners, [NAME=]RUN_DIR or [NAME=]RUN_DIR:STEPS")
    parser.add_argument("--block", type=int, default=1,
                        help="with --partner pool: carries per partner draw; interior carry ends are hidden from "
                             "PPO (default 1 = a fresh draw every episode, every episode end shown)")
    parser.add_argument("--set-ent-coef", action="store_true",
                        help="with --init-from: use --ent-coef in place of the loaded model's entropy bonus")
    parser.add_argument("--no-fail-clawback", dest="fail_clawback", action="store_false",
                        help="with --task onepost: a crash, detach or drop keeps the progress already "
                             "earned (default: it is clawed back). A timeout is not a failure here and "
                             "is unaffected. No effect with --discounted-shaping, so refused with it")
    parser.add_argument("--min-std", type=float,
                        help="floor on the policy's action spread (linear std, > 0): log std is clamped "
                             "from below before every rollout (default: no floor)")
    parser.add_argument("--route-margin", type=float, default=0.30,
                        help="with --route-progress: the route keeps the Bar centre this far (m) "
                             "outside the post edge")
    parser.add_argument("--route-clamp", action="store_true",
                        help="with --route-progress: cap the route radius per episode at "
                             "min(|goal - post|, |start - post|) - 0.05 m, so the start and goal stay outside the "
                             "disk and the potential is 0 at the goal")
    parser.add_argument("--route-body", action="store_true",
                        help="with --route-progress: route radius = post radius + 0.10 + the carried body's "
                             "half-extent toward the post (0.14 lengthwise .. 0.68 side-on), with the "
                             "--route-clamp cap; --route-margin is not used")
    parser.add_argument("--route-width", action="store_true",
                        help="with --route-progress: route radius = post radius + 0.10 + the carried body's "
                             "half-width ACROSS the travel direction (Bar centre -> goal): 0.14 lengthwise .. 0.68 "
                             "side-on, with the --route-clamp cap; --route-margin is not used; not with --route-body")
    parser.add_argument("--pass-bonus", type=float, default=0.0,
                        help="with --task onepost: one-time training bonus when the Bar centre first gets past "
                             "the post along the start->goal line in a BLOCKED scene, still clean (kept after)")
    parser.add_argument("--no-post", action="store_true",
                        help="with --task onepost: same floor, scenes and 2 s hold, but the post is "
                             "parked outside the walls (control twin)")
    parser.add_argument("--any-direction", action="store_true",
                        help="start and goal anywhere in x [0,3.5] y [-0.9,0.9], 0.75-3 m apart")
    parser.add_argument("--target-kl", type=float,
                        help="SB3 target_kl: stop an update's epochs early past this KL")
    parser.add_argument("--torch-threads", type=int, default=1,
                        help="learner threads for the network update (simulators are separate processes)")
    parser.add_argument("--lr-decay", action="store_true",
                        help="learning rate decays linearly from --lr to 0 over the run")
    parser.add_argument("--lr", type=float, default=3e-4, help="PPO learning rate (default 3e-4; fresh runs)")
    parser.add_argument("--n-epochs", type=int, default=10, help="PPO epochs per update (default 10; fresh runs)")
    parser.add_argument("--gae-lambda", type=float, default=0.95, help="GAE lambda (default 0.95; fresh runs)")
    parser.add_argument("--kl-adaptive", type=float, metavar="TARGET",
                        help="fresh runs: KL-following learning rate starting at --lr; after each update it is "
                             "divided by 1.5 if approx KL > 2 x TARGET and multiplied by 1.5 if < TARGET / 2, "
                             f"kept in {KL_LR_RANGE}; not with --lr-decay")
    parser.add_argument("--plateau-stop", type=float, nargs=4,
                        metavar=("ARM", "GAIN", "PATIENCE", "WINDOW"),
                        help="stop once levelled off, e.g. 0.5 0.01 2000000 500000: after success over "
                             "the last WINDOW Mover-steps first passes ARM, stop when PATIENCE steps "
                             "pass without beating the best by more than GAIN (default off)")
    args = parser.parse_args()
    if args.clearance_band is not None and (args.task not in POST_TASKS or not (
            np.isfinite(args.clearance_band) and args.clearance_band > 0)):
        parser.error("--clearance-band needs --task onepost and a finite value > 0")
    for flag, val in (("--time-obs", args.time_obs), ("--soft-contact-cost", args.soft_contact_cost)):
        if val not in (None, False) and args.task not in POST_TASKS:
            parser.error(f"{flag} needs --task onepost")
    if args.soft_contact_cost is not None and not (
            np.isfinite(args.soft_contact_cost) and args.soft_contact_cost > 0):
        parser.error("--soft-contact-cost must be finite and > 0")
    if args.set_ent_coef and args.init_from is None:
        parser.error("--set-ent-coef needs --init-from")
    if not args.fail_clawback and (args.task not in POST_TASKS or args.discounted_shaping):
        parser.error("--no-fail-clawback needs --task onepost and no --discounted-shaping "
                     "(discounted shaping closes at potential 0 on every failure anyway)")
    if not (np.isfinite(args.lr) and 0 < args.lr <= 1e-2) or args.n_epochs < 1 or not 0 < args.gae_lambda <= 1:
        parser.error("--lr must be in (0, 0.01], --n-epochs >= 1, --gae-lambda in (0, 1]")
    if args.kl_adaptive is not None and not (np.isfinite(args.kl_adaptive) and args.kl_adaptive > 0
                                             and not args.lr_decay):
        parser.error("--kl-adaptive needs TARGET > 0 and no --lr-decay")
    if args.init_from is not None and (args.lr != 3e-4 or args.n_epochs != 10 or args.gae_lambda != 0.95
                                       or args.kl_adaptive is not None):
        parser.error("--lr / --n-epochs / --gae-lambda / --kl-adaptive are for fresh runs (not --init-from)")
    if args.min_std is not None and not (np.isfinite(args.min_std) and args.min_std > 0):
        parser.error("--min-std must be finite and > 0")
    if not np.isfinite(args.ent_coef) or args.ent_coef < 0:
        parser.error("--ent-coef must be finite and >= 0")
    if args.init_std is not None and (args.init_from is None or not (
            np.isfinite(args.init_std) and args.init_std > 0)):
        parser.error("--init-std needs --init-from and a finite value > 0")
    if args.refit_post_obs is not None and (args.init_from is None or args.task not in POST_TASKS
                                             or args.no_post or args.refit_post_obs < 1):
        parser.error("--refit-post-obs needs --init-from, --task onepost with the post, and STEPS >= 1")
    if args.reinit_post_weights and (args.init_from is None or args.task not in POST_TASKS
                                     or args.no_post or args.recurrent):
        parser.error("--reinit-post-weights needs --init-from, --task onepost with the post, "
                     "and a feed-forward policy")
    if args.refit_post_obs is not None and args.recurrent:
        parser.error("--refit-post-obs supports feed-forward policies only (not --recurrent)")
    if args.blocked_share is not None and (args.task not in ("onepost", "postfloor") or args.no_post):
        parser.error("--blocked-share needs --task onepost or postfloor with the post")
    if args.waypoint_bonus is not None and not (
            args.task in ("onepost", "postfloor") and not args.no_post and not args.side_told
            and np.isfinite(args.waypoint_bonus) and args.waypoint_bonus >= 0 and args.both_informed_frac == 1.0
            and args.init_from is None):
        parser.error("--waypoint-bonus needs --task onepost/postfloor with the post, B >= 0, no --side-told, "
                     "--both-informed-frac 1.0 (the spot is given in the goal-line frame) and a fresh run")
    if args.waypoint_shares is not None and args.waypoint_bonus is None:
        parser.error("--waypoint-shares needs --waypoint-bonus")
    if args.waypoint_bonus is None and (args.waypoint_hidden or args.waypoint_pay != waypoint.PAY_ON
                                        or args.waypoint_guide is not None or args.waypoint_done_flag
                                        or args.waypoint_shared):
        parser.error("--waypoint-hidden / -pay / -guide / -done-flag / -shared need --waypoint-bonus")
    if args.waypoint_guide is not None and not (np.isfinite(args.waypoint_guide) and args.waypoint_guide > 0
                                                and args.action_hold == 1):
        parser.error("--waypoint-guide needs K > 0 (finite) and --action-hold 1 (gamma is per env decision)")
    try:  # from here on a 5-tuple in waypoint.CASES order
        args.waypoint_shares = (waypoint.DEFAULT_SHARES if args.waypoint_shares is None
                                else waypoint.parse_shares(args.waypoint_shares))
    except ValueError as e:
        parser.error(f"--waypoint-shares: {e}")
    if args.waypoint_bonus is not None and set(args.eval_modes or ["both"]) != {"both"}:
        parser.error("--waypoint-bonus: the end-of-run eval supports --eval-modes both only")
    if args.near_goal_frac and (args.task != "onepost" or args.no_post):
        parser.error("--near-goal-frac needs --task onepost with the post")
    if args.blocked_share is not None and not 0.0 <= args.blocked_share <= 1.0:
        parser.error("--blocked-share must be in [0, 1]")
    if args.blocked_share_ramp is not None and (args.blocked_share is None or args.blocked_share_ramp < 1):
        parser.error("--blocked-share-ramp needs --blocked-share and STEPS >= 1")
    if args.blocked_share_final != 0.5 and not (args.blocked_share_ramp and 0.0 <= args.blocked_share_final <= 1.0):
        parser.error("--blocked-share-final needs --blocked-share-ramp and a value in [0, 1]")
    if args.post_radius_max is not None and not (
            args.task == "onepost" and not args.no_post and not args.post_ladder
            and onepost.POST_RADIUS[1] <= args.post_radius_max <= PRACTICE_RADIUS_CAP):
        parser.error(f"--post-radius-max needs --task onepost with the post, no --post-ladder, and R in "
                     f"[{onepost.POST_RADIUS[1]}, {PRACTICE_RADIUS_CAP}]")
    if args.near_post_frac and not (args.task == "onepost" and not args.no_post and 0.0 < args.near_post_frac < 1.0
                                    and args.near_post_fade >= 1):
        parser.error("--near-post-frac needs --task onepost with the post, a value in (0, 1) and --near-post-fade >= 1")
    if args.near_goal_fade is not None and not (args.near_goal_frac > 0 and args.near_goal_fade >= 1):
        parser.error("--near-goal-fade needs --near-goal-frac > 0 and STEPS >= 1")
    if args.start_yaw_full and args.task not in POST_TASKS:
        parser.error("--start-yaw-full needs --task onepost")
    if args.post_ladder and not (args.task == "onepost" and not args.no_post and args.blocked_share is None):
        parser.error("--post-ladder needs --task onepost with the post and no --blocked-share (it trains on "
                     "BLOCKED scenes only)")
    if args.ladder_window != 200 and not args.post_ladder:
        parser.error("--ladder-window needs --post-ladder")
    if args.post_ladder and args.ladder_window < 10:
        parser.error("--ladder-window must be >= 10")
    if args.post_ladder and args.refit_post_obs is not None:
        parser.error("--refit-post-obs measures the post inputs on normal posts; not with --post-ladder")
    if args.fail_replay and not (args.task == "onepost" and not args.no_post and 0.0 < args.fail_replay < 1.0):
        parser.error("--fail-replay needs --task onepost with the post and a value in (0, 1)")
    if not 0.0 <= args.near_goal_frac < 1.0:
        parser.error("--near-goal-frac must be in [0, 1)")
    if args.frame_history is not None and not 1 <= args.frame_history <= 64:
        parser.error("--frame-history must be 1..64")
    if args.frame_history is not None and args.init_from is not None:
        parser.error("--frame-history changes the input width; it cannot warm start")
    if args.discounted_shaping and args.task not in POST_TASKS:
        parser.error("--discounted-shaping needs --task onepost")
    if args.batch_size is not None and args.batch_size < 1:
        parser.error("--batch-size must be >= 1")
    if args.hold_steps is not None and args.hold_steps < 1:
        parser.error("--hold-steps must be >= 1")
    if args.task in POST_TASKS and args.collision_cost < task_floor(args.task)["max_decisions"] * 0.005 \
            and not args.allow_cheap_crash:
        parser.error(f"--collision-cost {args.collision_cost} < {task_floor(args.task)['max_decisions'] * 0.005}: "
                     "crashing would be cheaper than a timeout (lesson 0055); "
                     "pass --allow-cheap-crash for a diagnostic")
    if args.post_range is not None and (args.task not in POST_TASKS or args.no_post
                                        or not (np.isfinite(args.post_range) and args.post_range > 0)):
        parser.error("--post-range needs --task onepost with the post and a finite value > 0")
    if args.post_fade and (args.post_range is None or not (np.isfinite(args.post_fade) and 0 < args.post_fade
                                                           < 2 * args.post_range)):
        parser.error("--post-fade needs --post-range and 0 < W < 2 M")
    if args.use_sde and (args.min_std is not None or args.init_std is not None or args.recurrent
                         or args.symmetric or args.init_from is not None):
        parser.error("--use-sde is for fresh feed-forward runs: not with --min-std, --init-std, --recurrent, "
                     "--symmetric or --init-from")
    if args.action_hold != 1 and (args.task not in POST_TASKS or not 2 <= args.action_hold <= 16
                                  or args.frame_history is not None or args.recurrent or args.time_obs):
        parser.error("--action-hold needs --task onepost, 2 <= K <= 16, and no --frame-history, --recurrent "
                     "or --time-obs")
    if args.init_from is not None and (args.init_from / "vecnormalize.pkl").is_file():
        import pickle
        with open(args.init_from / "vecnormalize.pkl", "rb") as f:
            if vecnorm_action_hold(pickle.load(f)) != args.action_hold:
                parser.error(f"--init-from {args.init_from} was trained with a different --action-hold")
    if (args.post_goal_frame or args.lookahead) and (args.task not in POST_TASKS or args.post_range is not None):
        parser.error("--post-goal-frame / --lookahead need --task onepost and no --post-range (the limited-range "
                     "mask does not cover their numbers)")
    if args.init_from is not None and (args.init_from / "vecnormalize.pkl").is_file():
        import pickle
        with open(args.init_from / "vecnormalize.pkl", "rb") as f:
            saved = vecnorm_obs_features(pickle.load(f), str(args.init_from))
        if saved != (args.post_goal_frame, args.lookahead):
            parser.error(f"--init-from {args.init_from} was trained with (--post-goal-frame, --lookahead) = "
                         f"{saved}; pass the same flags")
    if args.blank_parked and args.task not in POST_TASKS:
        parser.error("--blank-parked needs --task onepost")
    if args.init_from is not None and (args.init_from / "vecnormalize.pkl").is_file():
        import pickle
        with open(args.init_from / "vecnormalize.pkl", "rb") as f:
            saved = vecnorm_blank_parked(pickle.load(f), str(args.init_from))
        if saved != args.blank_parked:
            parser.error(f"--init-from {args.init_from} was trained with --blank-parked = {saved}; pass the same flag")
    if args.mirror_aug and (args.task not in POST_TASKS or args.recurrent or args.symmetric or args.use_sde):
        parser.error("--mirror-aug needs --task onepost and no --recurrent, --symmetric (already mirror-equivariant) "
                     "or --use-sde")
    if args.sde_sample_freq != -1 and (not args.use_sde or args.sde_sample_freq < 1):
        parser.error("--sde-sample-freq needs --use-sde and N >= 1 (or -1)")
    if (args.route_clamp or args.route_body or args.route_width) and not (
            args.task in POST_TASKS and args.route_progress):
        parser.error("--route-clamp / --route-body / --route-width need --task onepost and --route-progress")
    if args.route_body and args.route_width:
        parser.error("--route-body and --route-width are alternatives")
    if args.pass_bonus and not (args.task in POST_TASKS and np.isfinite(args.pass_bonus) and args.pass_bonus > 0):
        parser.error("--pass-bonus needs --task onepost and a finite value > 0")
    if (args.route_body or args.route_width) and args.route_margin != 0.30:
        parser.error("--route-margin is not used with --route-body / --route-width (the radius follows the body)")
    if args.init_from is not None and (args.init_from / "vecnormalize.pkl").is_file():
        sense = saved_post_sense(args.init_from)
        want = (args.post_range, float(args.post_fade or 0.0), "footprint")
        if sense[0] != args.post_range or (sense[0] is not None and sense != want):
            parser.error(f"--init-from {args.init_from} was trained with post range/fade/geometry "
                         f"{sense}; pass the same --post-range (and --post-fade), and version-1 'half' models "
                         f"cannot be continued with the footprint geometry")
    if args.init_from is not None and (args.init_from / "vecnormalize.pkl").is_file():
        known, band = saved_clearance_band(args.init_from)
        if known and band != args.clearance_band:
            parser.error(f"--init-from {args.init_from} was trained with --clearance-band {band}; "
                         "pass the same value (one change at a time)")
        if not known and args.clearance_band is not None:
            print(f"warning: {args.init_from} predates recorded clearance bands; it cannot be checked",
                  file=sys.stderr)
    check_symmetric_args(args)  # after the argument-only checks, before any worker starts
    if args.init_from is not None and saved_waypoint(args.init_from):
        raise SystemExit(f"--init-from {args.init_from} reads the waypoint input (slot 6); warm-starting a waypoint "
                         "model is not supported yet (it would drop or mis-pin that input)")
    check_side_told_args(args)
    import sb3_pool
    sb3_pool.check_args(args)
    torch.set_num_threads(args.torch_threads)
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    if (out / POST_RANGE_FILE).exists():  # sidecars are no longer written; any one here is stale
        raise SystemExit(f"{out / POST_RANGE_FILE} is left from an earlier run; use a fresh --output-dir")

    def make(i):
        return lambda: PairEnv(args.seed * 10_000 + i, args.width,
                               args.success_radius, args.both_informed_frac,
                               random_goal=args.random_goal,
                               any_direction=args.any_direction, task=args.task,
                               no_post=args.no_post, hold_steps=args.hold_steps,
                               route_progress=args.route_progress,
                               trip_progress=args.trip_progress,
                               route_margin=args.route_margin,
                               collision_cost=args.collision_cost,
                               fail_clawback=args.fail_clawback,
                               shaping_gamma=args.gamma if args.discounted_shaping else None,
                               timeout_terminal=args.timeout_terminal,
                               clearance_band=args.clearance_band,
                               time_obs=args.time_obs, frame_history=args.frame_history,
                               soft_contact_cost=args.soft_contact_cost,
                               blocked_share=args.blocked_share,
                               blocked_share_ramp=args.blocked_share_ramp,
                               near_goal_frac=args.near_goal_frac, lanes=args.lanes,
                               post_range=args.post_range, post_fade=args.post_fade,
                               action_hold=args.action_hold,
                               route_clamp=args.route_clamp, route_body=args.route_body,
                               pass_bonus=args.pass_bonus,
                               near_post_frac=args.near_post_frac, near_post_fade=args.near_post_fade,
                               near_goal_fade=args.near_goal_fade, start_yaw_full=args.start_yaw_full,
                               route_width=args.route_width,
                               post_ladder=args.post_ladder, fail_replay=args.fail_replay,
                               post_goal_frame=args.post_goal_frame, lookahead=args.lookahead,
                               side_told_frac=args.side_told or 0.0,
                               blocked_share_final=args.blocked_share_final,
                               post_radius_max=args.post_radius_max,
                               blank_parked=args.blank_parked,
                               **({"waypoint_bonus": args.waypoint_bonus,
                                   "waypoint_shares": tuple(args.waypoint_shares),
                                   "waypoint_hidden": args.waypoint_hidden,
                                   "waypoint_pay": args.waypoint_pay,
                                   "waypoint_guide": args.waypoint_guide or 0.0,
                                   "waypoint_gamma": args.gamma,
                                   "waypoint_done_flag": args.waypoint_done_flag,
                                   "waypoint_shared": args.waypoint_shared}
                                  if args.waypoint_bonus is not None else {}),
                               **({"learners_per_lane": 1} if args.partner == "pool" else {}))

    from stable_baselines3.common.vec_env import DummyVecEnv as InProcessVecEnv  # (main imports DummyVecEnv locally later)
    from shm_vec_env import ShmSubprocVecEnv  # SubprocVecEnv with a shared-memory step; same results
    vec_cls = InProcessVecEnv if args.in_process else (SubprocVecEnv if args.pickle_pipes else ShmSubprocVecEnv)
    pool_names = None
    if args.partner == "pool":  # one learner per lane; partners load inside each env worker
        pool_names = sb3_pool.prepare(args, out)

        def make_pool(i):
            return lambda: sb3_pool.make_lane(make(i), args.seed * 10_000 + i, args.partner_specs, args.block)

        robots = vec_cls([make_pool(i) for i in range(args.lanes)])
    else:
        robots = RobotVecEnv(vec_cls([make(i) for i in range(args.lanes)]))
    if args.recurrent:
        from sb3_contrib import RecurrentPPO as Algo
        policy = "MlpLstmPolicy"
    else:
        from stable_baselines3 import PPO as Algo
        policy = "MlpPolicy"
    if args.symmetric:
        import sb3_symmetric
        policy = sb3_symmetric.SymmetricActorCriticPolicy
    if args.mirror_aug:  # a PPO subclass (plain PPO otherwise, so default runs are unchanged)
        import sb3_mirror_aug
        Algo = sb3_mirror_aug.MirrorAugPPO
    if args.init_from:
        venv = VecNormalize.load(str(args.init_from / "vecnormalize.pkl"), robots)
        venv.training = True
        set_post_range(venv, args.post_range, args.post_fade)
        set_clearance_band(venv, args.clearance_band)
        set_action_hold(venv, args.action_hold)
        set_obs_features(venv, args.post_goal_frame, args.lookahead)
        set_blank_parked(venv, args.blank_parked)
        if args.symmetric:
            sb3_symmetric.mirror_normalizer(venv)
        if args.mirror_aug and venv.norm_obs:
            sb3_mirror_aug.mirror_normalizer(venv)
        if args.side_told:
            set_side_told(venv, args.side_told)
        if args.waypoint_bonus is not None:
            set_waypoint(venv, args.waypoint_bonus, args.waypoint_shares, args.waypoint_hidden, args.waypoint_pay,
                         args.waypoint_guide, args.waypoint_done_flag, args.waypoint_shared)
        set_task(venv, args.task)
        # batch_size may be changed on a loaded model (e.g. with more --lanes); it is applied
        # before SB3 rebuilds its rollout buffer. Other update settings are not applied on this
        # branch (dev/openfloor's init_overrides does), so a differing value is refused below.
        model = Algo.load(args.init_from / "model.zip", env=venv, device="cpu",
                          **init_load_kwargs(args))
        if args.batch_size is not None:
            print(f"--init-from: batch_size set to {args.batch_size}", flush=True)
        if args.refit_post_obs is not None:
            from stable_baselines3.common.vec_env import DummyVecEnv

            width = venv.obs_rms.mean.shape[-1]
            idx = post_obs_index(width)
            # a separate calibration env: same settings, its own seeds (training lanes use seed*10000 + i)
            calib = RobotVecEnv(DummyVecEnv([make(5_000 + i) for i in range(8)]))
            r = refit_obs_entries(venv, model, calib, args.refit_post_obs, idx,
                                  np.tile(POST_FLOOR_STD, width // FRAME_SIZE), scene_col=4)
            calib.close()
            print(f"--refit-post-obs: {r['samples']} samples, {r['scenes']} distinct posts, "
                  f"clipped {r['clipped_frac']:.4f}; post input std (newest frame) "
                  f"{np.round(r['old_std'][-9:], 4).tolist()} -> {np.round(r['new_std'][-9:], 4).tolist()}",
                  flush=True)
        if args.reinit_post_weights:
            r = reinit_input_columns(model, post_obs_index(venv.obs_rms.mean.shape[-1]), seed=args.seed)
            print("--reinit-post-weights: post-input column std (old, new, other columns) "
                  + ", ".join(f"{k} {tuple(round(x, 4) for x in v)}" for k, v in r.items()), flush=True)
        if args.init_std is not None:
            old = reset_action_std(model, args.init_std)
            print(f"--init-from: action std {old} -> {args.init_std}", flush=True)
        diff = warm_settings_diff(model, args)
        if diff or args.lr_decay or args.no_obs_norm:
            raise SystemExit(f"--init-from: settings differ from the loaded model (given, loaded): "
                             f"{diff}; lr_decay={args.lr_decay}, no_obs_norm={args.no_obs_norm}")
    else:
        venv = VecNormalize(robots, gamma=args.gamma, norm_obs=not args.no_obs_norm)
        set_post_range(venv, args.post_range, args.post_fade)
        set_clearance_band(venv, args.clearance_band)
        set_action_hold(venv, args.action_hold)
        set_obs_features(venv, args.post_goal_frame, args.lookahead)
        set_blank_parked(venv, args.blank_parked)
        if args.symmetric:
            sb3_symmetric.mirror_normalizer(venv)
        if args.mirror_aug and venv.norm_obs:
            sb3_mirror_aug.mirror_normalizer(venv)
        if args.side_told:
            set_side_told(venv, args.side_told)
        if args.waypoint_bonus is not None:
            set_waypoint(venv, args.waypoint_bonus, args.waypoint_shares, args.waypoint_hidden, args.waypoint_pay,
                         args.waypoint_guide, args.waypoint_done_flag, args.waypoint_shared)
        set_task(venv, args.task)
        model = Algo(
            policy, venv,
            n_steps=args.n_steps,  # default 512 x 32 Mover-envs = 16,384 samples/update
            batch_size=2048 if args.batch_size is None else args.batch_size, n_epochs=args.n_epochs, gamma=args.gamma, gae_lambda=args.gae_lambda,
            learning_rate=lr_schedule(args.lr_decay, args.lr),
            target_kl=args.target_kl, clip_range=0.2, ent_coef=args.ent_coef,
            # gSDE: SB3's default log_std_init 0 gives an initial action spread of about 10 here (stand-in review);
            # -2.3 brings it to about 1, the plain policy's starting spread, so only the noise's correlation changes.
            policy_kwargs={"net_arch": [256, 256], **({"log_std_init": GSDE_LOG_STD_INIT} if args.use_sde else {})},
            **({"use_sde": True, "sde_sample_freq": args.sde_sample_freq} if args.use_sde else {}),
            seed=args.seed, device="cpu", verbose=0,
        )
    from stable_baselines3.common.logger import configure
    # Diagnostics: SB3's own per-update stats (approx_kl, clip_fraction, std, value_loss,
    # explained_variance, ...) to progress.csv. Logging only; learning is unchanged.
    model.set_logger(configure(str(out), ["csv"]))
    callbacks = [OutcomeLog(out / "outcomes.jsonl", plateau=args.plateau_stop, side_told=bool(args.side_told),
                            pool=pool_names)]
    if args.min_std is not None:
        callbacks.append(StdFloor(args.min_std))
    if args.kl_adaptive is not None:
        callbacks.append(KLAdaptiveLR(args.kl_adaptive, args.lr))
    if args.post_ladder:
        callbacks.append(LadderCallback(robots.pairs, args.ladder_window))
    if args.checkpoint_every:
        callbacks.append(CheckpointCallback(
            save_freq=max(1, args.checkpoint_every // venv.num_envs),
            save_path=str(out / "checkpoints"), name_prefix="model",
            save_vecnormalize=True,
        ))
    model.learn(args.robot_steps, callback=CallbackList(callbacks),
                reset_num_timesteps=True)
    if args.min_std is not None:  # the saved model carries the spread it would sample with
        clamp_log_std(model, float(np.log(args.min_std)))
    model.save(out / "model.zip")
    venv.save(str(out / "vecnormalize.pkl"))
    venv.training = False
    rows = evaluate(model, venv, args, args.eval_modes, args.eval_scenes)
    (out / "eval.json").write_text(json.dumps(rows, indent=1) + "\n")
    print(json.dumps([{k: v for k, v in r.items() if k != "trips"} for r in rows]))  # per-trip rows: eval.json
    venv.close()


if __name__ == "__main__":
    main()
