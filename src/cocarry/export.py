"""JSON evaluation summaries and top-down carrying replays."""

import json
import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, Literal, TypedDict, get_args

import numpy as np

from cocarry.env import (
    ARENA_X_BOUNDS,
    ARENA_Y_BOUNDS,
    BAR_HALF_LENGTH,
    BAR_HALF_WIDTH,
    GOAL_CENTER,
    GOAL_RADIUS,
    MOVER_RADIUS,
    CarryingInfo,
    ObstacleSlot,
    Outcome,
)

if TYPE_CHECKING:
    from cocarry.eval import MatchResult

_ENDS = ("minus_end", "plus_end")
_ORIENTATIONS = ("a_at_minus_end", "a_at_plus_end")


class TrajectoryFrame(TypedDict):
    step: int
    time: float
    bar_pose: list[float]
    bar_height: float
    mover_poses: list[list[float]]
    wrist_force_norms: list[float]
    wrist_moment_norms: list[float]


def trajectory_frame(info: CarryingInfo) -> TrajectoryFrame:
    """Create one replay sample from privileged Step telemetry."""
    return {
        "step": info.step_count,
        "time": round(info.time, 6),
        "bar_pose": info.bar_pose.round(6).tolist(),
        "bar_height": round(info.bar_height, 6),
        "mover_poses": info.mover_poses.round(6).tolist(),
        "wrist_force_norms": info.wrist_force_norms.round(6).tolist(),
        "wrist_moment_norms": info.wrist_moment_norms.round(6).tolist(),
    }


def write_trajectory(
    path: Path,
    frames: list[TrajectoryFrame],
    *,
    outcome: Outcome,
    seed: int | None,
    swapped: bool,
    pillar_offset: float | None,
    obstacles: tuple[ObstacleSlot, ...],
    stride: int,
    goal_center: tuple[float, float] = GOAL_CENTER,
) -> None:
    """Write a compact, versioned replay file under the caller's results directory."""
    path.parent.mkdir(parents=True, exist_ok=True)
    trace = {
        "schema_version": 1,
        "seed": seed,
        "swapped": swapped,
        "outcome": outcome,
        "pillar_offset": pillar_offset,
        "steps": frames[-1]["step"],
        "stride": stride,
        "mover_order": _ENDS,
        "arena": {"x_bounds": ARENA_X_BOUNDS, "y_bounds": ARENA_Y_BOUNDS},
        "goal": {"center": goal_center, "radius": GOAL_RADIUS},
        "obstacles": [asdict(slot) for slot in obstacles],
        "frames": frames,
    }
    path.write_text(json.dumps(trace, separators=(",", ":"), allow_nan=False) + "\n")


@dataclass(frozen=True)
class ReplayActor:
    arm: str
    seed: int | None = None


@dataclass(frozen=True)
class TrajectoryMatch:
    result: "MatchResult"
    actor_a: ReplayActor
    actor_b: ReplayActor
    kind: Literal["own_pair", "stranger", "reference"]


def write_sample_trajectories(path: str | Path, matches: Iterable[TrajectoryMatch]) -> Path:
    """Bundle selected run_match traces with their pairing metadata."""
    replays = []
    for match in matches:
        result = match.result
        if result.trace_path is None:
            raise ValueError("sample matches must be run with trace_path")
        trace = _read_json(result.trace_path)
        _check(trace, {"schema_version": _version, "seed": _optional(_INTEGER)}, "trace")
        if any(
            trace.get(key) != getattr(result, key)
            for key in ("outcome", "steps", "swapped", "pillar_offset")
        ):
            raise ValueError(f"trace metadata does not match its result: {result.trace_path}")
        scene_seed = trace["seed"]
        actor_seeds = (
            [
                int(child.generate_state(1)[0])
                for child in np.random.SeedSequence(scene_seed).spawn(2)
            ]
            if scene_seed is not None
            else None
        )
        replays.append(
            {
                **{key: value for key, value in trace.items() if key != "schema_version"},
                "actor_a": asdict(match.actor_a),
                "actor_b": asdict(match.actor_b),
                "actor_reset_seeds": actor_seeds,
                "kind": match.kind,
                "end_orientation": _ORIENTATIONS[result.swapped],
                "route_side": result.route_side,
            }
        )
    payload = {
        "schema_version": 1,
        "geometry": {
            "bar_half_length": BAR_HALF_LENGTH,
            "bar_half_width": BAR_HALF_WIDTH,
            "mover_radius": MOVER_RADIUS,
        },
        "matches": replays,
    }
    _validate_trajectory_payload(payload, "sample_trajectories")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, separators=(",", ":"), allow_nan=False) + "\n", encoding="utf-8"
    )
    return path


def _read_json(path: str | Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _check(value, shape, location: str) -> None:
    if isinstance(shape, Mapping):
        if not isinstance(value, dict):
            raise ValueError(f"{location}: expected an object")
        for key, field_shape in shape.items():
            if key not in value:
                raise ValueError(f"{location}.{key}: missing field")
            _check(value[key], field_shape, f"{location}.{key}")
    elif not shape(value, location):
        raise ValueError(f"{location}: invalid value")


def _array(item_shape, *, size: int | None = None, minimum: int = 0):
    def check_items(value, location):
        if not isinstance(value, list) or len(value) < minimum:
            return False
        if size is not None and len(value) != size:
            return False
        for index, item in enumerate(value):
            _check(item, item_shape, f"{location}[{index}]")
        return True

    return check_items


def _optional(shape):
    def check_optional(value, location):
        if value is not None:
            _check(value, shape, location)
        return True

    return check_optional


def _one_of(*choices):
    return _predicate(lambda value: value in choices)


def _predicate(test):
    return lambda value, _location: test(value)


@_predicate
def _version(value):
    return type(value) is int and value == 1


def _count(value):
    return type(value) is int and value >= 0


@_predicate
def _positive_count(value):
    return _count(value) and value > 0


def _number(value):
    return type(value) in (int, float) and math.isfinite(value)


@_predicate
def _nonnegative(value):
    return _number(value) and value >= 0


@_predicate
def _positive(value):
    return _number(value) and value > 0


@_predicate
def _string(value):
    return isinstance(value, str) and bool(value)


@_predicate
def _boolean(value):
    return type(value) is bool


_INTEGER = _predicate(_count)
_FINITE = _predicate(_number)
_ACTOR = {"arm": _string, "seed": _optional(_INTEGER)}
_OUTCOME = _one_of(*get_args(Outcome))
_SIDE = _optional(_one_of("north", "south"))
_POINT = _array(_FINITE, size=2)
_POSE = _array(_FINITE, size=3)
_FRAME = {
    "step": _INTEGER,
    "time": _nonnegative,
    "bar_pose": _POSE,
    "bar_height": _FINITE,
    "mover_poses": _array(_POSE, size=2),
    "wrist_force_norms": _array(_nonnegative, size=2),
    "wrist_moment_norms": _array(_nonnegative, size=2),
}
_REPLAY = {
    "actor_a": _ACTOR,
    "actor_b": _ACTOR,
    "kind": _one_of("own_pair", "stranger", "reference"),
    "seed": _optional(_INTEGER),
    "actor_reset_seeds": _optional(_array(_INTEGER, size=2)),
    "swapped": _boolean,
    "end_orientation": _one_of(*_ORIENTATIONS),
    "mover_order": _predicate(lambda value: value == list(_ENDS)),
    "outcome": _OUTCOME,
    "route_side": _SIDE,
    "pillar_offset": _optional(_FINITE),
    "steps": _positive_count,
    "stride": _positive_count,
    "arena": {"x_bounds": _POINT, "y_bounds": _POINT},
    "goal": {"center": _POINT, "radius": _positive},
    "obstacles": _array(
        {
            "kind": _one_of("circle", "box"),
            "center": _POINT,
            "radius": _nonnegative,
            "half_extents": _POINT,
            "yaw": _FINITE,
        }
    ),
    "frames": _array(_FRAME, minimum=2),
}


def _validate_trajectory_payload(payload: dict, location: str) -> None:
    _check(
        payload,
        {
            "schema_version": _version,
            "geometry": {
                "bar_half_length": _positive,
                "bar_half_width": _positive,
                "mover_radius": _positive,
            },
            "matches": _array(_REPLAY, minimum=1),
        },
        location,
    )
    for index, replay in enumerate(payload["matches"]):
        prefix = f"{location}.matches[{index}]"
        if replay["end_orientation"] != _ORIENTATIONS[replay["swapped"]]:
            raise ValueError(f"{prefix}.end_orientation: inconsistent with swapped")
        frames = replay["frames"]
        steps, stride = replay["steps"], replay["stride"]
        if (
            frames[-1]["step"] != steps
            or len(frames) != (steps - 1) // stride + 2
            or any(frame["step"] != i * stride for i, frame in enumerate(frames[:-1]))
        ):
            raise ValueError(f"{prefix}.frames: expected initial, stride and terminal Steps")


def validate_trajectories(path: str | Path) -> dict:
    """Read a sample replay bundle and raise ValueError for invalid schema data."""
    payload = _read_json(path)
    _validate_trajectory_payload(payload, str(path))
    return payload


def write_calibration_status(path: Path, calibration: dict, throughput: dict) -> dict:
    """Write a versioned Day-1 status that later evaluation summaries can include."""
    status = {
        "schema_version": 1,
        **calibration,
        "throughput": throughput,
        "passed": (
            calibration["safe_negatives"]["passed"]
            and calibration["opposed_drive"]["passed"]
            and calibration["span_error"]["passed"]
            and throughput["passed"]
        ),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(status, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return status


def write_summary(path: str | Path, report: dict, *, calibration_status: dict) -> Path:
    """Write the versioned cross-play report with its Day-1 calibration evidence."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {**report, "schema_version": 1, "calibration_status": calibration_status}
    path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return path


def merge_pulse_summary(
    path: str | Path,
    arms: dict[str, dict],
    *,
    calibration_status: dict,
    settings: dict | None = None,
) -> Path:
    """Add or replace per-arm Mirrored Partner-Pulse deltas in a summary.

    Everything else in an existing summary is kept, including pulse entries for
    other arms. A missing summary is created with the calibration status.
    `settings` (probe parameters, snapshot source) replace top-level pulse fields.
    """
    path = Path(path)
    if path.exists():
        payload = json.loads(path.read_text(encoding="utf-8"))
    else:
        payload = {"schema_version": 1, "calibration_status": calibration_status}
    pulse = payload.setdefault("mirrored_pulse", {"threshold_m_per_s": 0.03, "arms": {}})
    pulse.update(settings or {})
    pulse["arms"].update(arms)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return path


def _values(item_shape, *, minimum: int = 0):
    def check_values(value, location):
        if not isinstance(value, dict) or len(value) < minimum:
            return False
        for key, item in value.items():
            _check(item, item_shape, f"{location}.{key}")
        return True

    return check_values


def _strata(shape):
    return dict.fromkeys(("held_out", "centered"), shape)


_RATE = _predicate(lambda value: _number(value) and 0 <= value <= 1)
_CI = _predicate(
    lambda value: (
        isinstance(value, list)
        and len(value) == 2
        and all(_number(endpoint) for endpoint in value)
        and value[0] <= value[1]
    )
)
_COUNTS = {
    "trials": _positive_count,
    "outcomes": dict.fromkeys(get_args(Outcome), _INTEGER),
    "route_sides": dict.fromkeys(("north", "south", "unreached"), _INTEGER),
    "success_rate": _RATE,
}
_MATCH_SCORE = {
    "scene_seed": _INTEGER,
    "outcome": _OUTCOME,
    "route_side": _SIDE,
    "steps": _positive_count,
}
_STRATUM_SCORE = {
    **_COUNTS,
    "orientations": dict.fromkeys(
        _ORIENTATIONS,
        {
            **_COUNTS,
            "matches": _array(_MATCH_SCORE, minimum=1),
        },
    ),
}
_CROSS_PLAY = {
    "scene_seed": _INTEGER,
    "scenes": _strata(_array({"seed": _INTEGER, "offset": _FINITE}, minimum=1)),
    "training": _values(
        _array(
            {
                "seed": _INTEGER,
                "steps": _positive_count,
                "steps_per_second": _positive,
                "checkpoint": _string,
            },
            minimum=1,
        ),
        minimum=1,
    ),
    "cells": _array(
        {
            "kind": _one_of("own_pair", "stranger"),
            "actor_a": _ACTOR,
            "actor_b": _ACTOR,
            "strata": _strata(_STRATUM_SCORE),
        },
        minimum=1,
    ),
    "bootstrap": {
        "unit": _one_of("scene_seed"),
        "stratified_by": _one_of("pillar_offset"),
        "conditional_on": _one_of("training_seed_roster"),
        "samples": _positive_count,
        "seed": _INTEGER,
    },
    "contrasts": _values(
        _values(
            _strata(
                {
                    "own_pair_success": _RATE,
                    "stranger_success": _RATE,
                    "own_pair_minus_stranger": _FINITE,
                    "ci95": _CI,
                }
            )
        ),
        minimum=1,
    ),
}
_PULSE_SETUP = {
    "force_n": _positive,
    "pulse_steps": _positive_count,
    "window_steps": _positive_count,
}
_PULSE_VERDICT = {"threshold_m_per_s": _positive, "passes_kill_clause": _boolean}
_PULSE_SEED = {
    **_PULSE_SETUP,
    **_PULSE_VERDICT,
    "snapshots": _positive_count,
    "samples": _positive_count,
    "signed_vy": {
        "mean": _FINITE,
        "ci95": _CI,
        "per_snapshot": _array(_FINITE, minimum=1),
        "by_responder": dict.fromkeys(_ENDS, _FINITE),
    },
    "plus_vy_mean": _FINITE,
    "minus_vy_mean": _FINITE,
    "brake_vx_mean": _FINITE,
    "responder_measured_vy_mean": _FINITE,
    "partner_measured_vy_mean": _FINITE,
    "branch_outcomes": _values(_INTEGER, minimum=1),
}
_PULSE_ARM = {
    **_PULSE_VERDICT,
    "signed_vy_mean": _FINITE,
    "brake_vx_mean": _FINITE,
    "seeds_passing": _INTEGER,
    "seeds": _values(_PULSE_SEED, minimum=1),
}
_PULSE_SETTINGS = {
    **_PULSE_SETUP,
    "metric": _string,
    "reference": {
        "source": _string,
        "seed": _INTEGER,
        "snapshots": _positive_count,
        "bar_x_marks": _array(_FINITE, minimum=1),
        "cells": _array(
            {
                "pillar_offset": _FINITE,
                "route": _one_of("north", "south"),
                "bar_x_mark": _FINITE,
                "scene_seed": _INTEGER,
            },
            minimum=1,
        ),
    },
}


def validate_summary(path: str | Path) -> dict:
    """Read a version 1 cross-play or pulse-only summary, checking present sections."""
    summary = _read_json(path)
    location = str(path)
    _check(
        summary, {"schema_version": _version, "calibration_status": {"passed": _boolean}}, location
    )
    if "mirrored_pulse" not in summary or _CROSS_PLAY.keys() & summary.keys():
        _check(summary, _CROSS_PLAY, location)
    if "mirrored_pulse" in summary:
        pulse = summary["mirrored_pulse"]
        location = f"{location}.mirrored_pulse"
        _check(pulse, {"threshold_m_per_s": _positive, "arms": _values(_PULSE_ARM)}, location)
        _check(
            pulse, {key: shape for key, shape in _PULSE_SETTINGS.items() if key in pulse}, location
        )
    return summary


@dataclass(frozen=True)
class _Example:
    actor_a: ReplayActor
    actor_b: ReplayActor
    kind: Literal["own_pair", "stranger", "reference"]
    scene_seed: int
    pillar_offset: float
    swapped: bool = False


def _scored_examples(summary: dict) -> list[_Example]:
    examples = []
    offsets = {
        scene["seed"]: scene["offset"] for scenes in summary["scenes"].values() for scene in scenes
    }
    for arm in summary["training"]:
        for kind in ("own_pair", "stranger"):
            by_side = {}
            for cell in summary["cells"]:
                if cell["actor_a"]["arm"] != arm or cell["kind"] != kind:
                    continue
                a, b = (ReplayActor(**cell[key]) for key in ("actor_a", "actor_b"))
                for stratum in ("held_out", "centered"):
                    orientations = cell["strata"][stratum]["orientations"]
                    for swapped, orientation in enumerate(_ORIENTATIONS):
                        for game in orientations[orientation]["matches"]:
                            side, seed = game["route_side"], game["scene_seed"]
                            # Prefer an intact finish, then the first recorded match on that side.
                            priority = game["outcome"] == "success"
                            if side not in by_side or priority > by_side[side][0]:
                                by_side[side] = (
                                    priority,
                                    _Example(a, b, kind, seed, offsets[seed], bool(swapped)),
                                )
            reached = [by_side[side][1] for side in ("north", "south") if side in by_side]
            examples.extend(reached or [example for _, example in by_side.values()])
    return examples


def _checkpoint_examples(roster: Mapping[ReplayActor, Path], scene_seed: int) -> list[_Example]:
    examples = []
    for arm in dict.fromkeys(player.arm for player in roster):
        own = next(player for player in roster if player.arm == arm)
        same_arm = next((p for p in roster if p.arm == arm and p != own), None)
        other_arm = next((p for p in roster if p.arm != arm), ReplayActor("Always-South"))
        examples.extend(
            [
                _Example(own, own, "own_pair", scene_seed, -0.12),
                _Example(own, own, "own_pair", scene_seed, 0.12, swapped=True),
                _Example(own, same_arm or other_arm, "stranger", scene_seed, 0.12),
            ]
        )
    return examples


def write_checkpoint_trajectories(
    path: str | Path,
    *,
    summary: str | Path | None = None,
    checkpoints: Mapping[str, Sequence[str | Path]] | None = None,
) -> Path:
    """Replay representative matches from a summary or explicit checkpoint roster.

    A summary supplies the original scene and end assignment for each example.
    Explicit checkpoints use fixed, seeded starts. Pass an empty checkpoint
    mapping for K, Oracle and scripted reference examples only.
    """
    # run_match imports the single-trace writer from this module.
    from cocarry.certify import task1_start
    from cocarry.classical import Classical
    from cocarry.cross_eval import DEFAULT_SCENE_SEED
    from cocarry.env import CarryingEnv
    from cocarry.eval import run_match
    from cocarry.oracle import AlwaysNorth, AlwaysSouth, Oracle
    from cocarry.train import load_actors

    if (summary is None) == (checkpoints is None):
        raise ValueError("provide either a cross-play summary or a checkpoint roster")
    factories = {
        "K": Classical,
        "Oracle-North": lambda: Oracle("north"),
        "Oracle-South": lambda: Oracle("south"),
        "Always-North": AlwaysNorth,
        "Always-South": AlwaysSouth,
    }
    roster = {}
    scene_seed = DEFAULT_SCENE_SEED
    pre_pillar = short_goal = False
    if summary is not None:
        metrics = validate_summary(summary)
        if "training" not in metrics:
            raise ValueError("replay selection requires a cross-play summary with checkpoints")
        scene_seed = metrics["scene_seed"]
        task = metrics.get("task1", {})
        pre_pillar = task.get("pre_pillar", False)
        short_goal = task.get("short_goal", False)
        roster = {
            ReplayActor(arm, run["seed"]): Path(run["checkpoint"])
            for arm, runs in metrics["training"].items()
            for run in runs
        }
        examples = _scored_examples(metrics)
    else:
        import torch

        for arm, paths in checkpoints.items():
            if not arm or arm in factories:
                raise ValueError(f"expected a learned arm, got {arm!r}")
            for checkpoint in paths:
                payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
                identity = ReplayActor(arm, payload["config"]["seed"])
                if identity in roster:
                    raise ValueError(f"expected one checkpoint for {arm} seed {identity.seed}")
                roster[identity] = Path(checkpoint)
        examples = _checkpoint_examples(roster, scene_seed)

    classical = ReplayActor("K")
    north, south = ReplayActor("Oracle-North"), ReplayActor("Oracle-South")
    examples.extend(
        [
            _Example(classical, classical, "own_pair", scene_seed, -0.12),
            _Example(classical, classical, "own_pair", scene_seed, 0.12, swapped=True),
            _Example(north, north, "reference", scene_seed, 0.0),
            _Example(south, south, "reference", scene_seed, 0.0, swapped=True),
            _Example(
                ReplayActor("Always-North"),
                ReplayActor("Always-South"),
                "stranger",
                scene_seed,
                0.0,
            ),
        ]
    )
    loaded = {}
    for example in examples:
        for player in (example.actor_a, example.actor_b):
            if player in roster and player not in loaded:
                loaded[player] = load_actors(roster[player])

    def actor(player: ReplayActor, index: int):
        return loaded[player][index] if player in loaded else factories[player.arm]()

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    env = CarryingEnv(short_goal=short_goal)
    with TemporaryDirectory(dir=path.parent) as scratch:
        matches = []
        for index, example in enumerate(examples):
            match = run_match(
                env,
                actor(example.actor_a, 0),
                actor(example.actor_b, 1),
                seed=example.scene_seed,
                swapped=example.swapped,
                reset_options=task1_start(
                    example.scene_seed, example.pillar_offset, pre_pillar=pre_pillar
                ),
                trace_path=Path(scratch) / f"{index}.json",
                trace_stride=10,
            )
            matches.append(TrajectoryMatch(match, example.actor_a, example.actor_b, example.kind))
        return write_sample_trajectories(path, matches)
