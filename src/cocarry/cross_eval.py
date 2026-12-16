"""Task 1 Own-Pair and Stranger evaluation on paired held-out starts."""

import json
from collections.abc import Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from itertools import permutations, product
from multiprocessing import get_context
from pathlib import Path
from typing import get_args

import numpy as np

from cocarry.certify import task1_start
from cocarry.classical import Classical
from cocarry.env import PILLAR_OFFSETS, CarryingEnv, Outcome
from cocarry.eval import MatchResult, run_match
from cocarry.oracle import AlwaysNorth, AlwaysSouth
from cocarry.policies import Actor
from cocarry.train import load_actors

DEFAULT_SCENE_SEED = 1707
STARTS_PER_STRATUM = 30
_BOOTSTRAP_SEED = 1708
_PEERS = {"K": Classical, "Always-North": AlwaysNorth, "Always-South": AlwaysSouth}
_ORIENTATIONS = {"a_at_minus_end": False, "a_at_plus_end": True}


@dataclass(frozen=True)
class _Scene:
    seed: int
    offset: float


@dataclass(frozen=True)
class _Player:
    arm: str
    seed: int | None = None
    checkpoint: Path | None = None

    def actor(self, index: int) -> Actor:
        if self.checkpoint is None:
            return _PEERS[self.arm]()
        return load_actors(self.checkpoint)[index]

    def identity(self) -> dict:
        return {"arm": self.arm, "seed": self.seed}


def _scene_roster(seed: int, count: int) -> dict[str, list[_Scene]]:
    if seed < 0 or count < 1:
        raise ValueError("expected a nonnegative scene seed and a positive start count")
    rng = np.random.default_rng(seed)
    scene_seeds = np.random.SeedSequence(seed).generate_state(2 * count).tolist()
    offsets = np.resize(PILLAR_OFFSETS, count)
    rng.shuffle(offsets)
    return {
        "held_out": [_Scene(s, float(offset)) for s, offset in zip(scene_seeds[:count], offsets)],
        "centered": [_Scene(s, 0.0) for s in scene_seeds[count:]],
    }


def _counts(matches: list[MatchResult]) -> dict:
    outcomes = dict.fromkeys(get_args(Outcome), 0)
    sides = dict.fromkeys(("north", "south", "unreached"), 0)
    for match in matches:
        outcomes[match.outcome] += 1
        sides[match.route_side or "unreached"] += 1
    return {
        "trials": len(matches),
        "outcomes": outcomes,
        "route_sides": sides,
        "success_rate": outcomes["success"] / len(matches),
    }


def _play(
    actors: tuple[Actor, Actor], scenes: list[_Scene], pre_pillar: bool, short_goal: bool
) -> dict[str, list[MatchResult]]:
    env = CarryingEnv(short_goal=short_goal)
    return {
        orientation: [
            run_match(
                env,
                *actors,
                seed=scene.seed,
                swapped=swapped,
                reset_options=task1_start(scene.seed, scene.offset, pre_pillar=pre_pillar),
            )
            for scene in scenes
        ]
        for orientation, swapped in _ORIENTATIONS.items()
    }


def score_own_pair(
    actors: tuple[Actor, Actor],
    *,
    scene_seed: int = DEFAULT_SCENE_SEED,
    starts_per_stratum: int = STARTS_PER_STRATUM,
    pre_pillar: bool = False,
    short_goal: bool = False,
) -> dict:
    """Score a pair on the same seeded starts used by cross-evaluation."""
    return {
        stratum: _counts(
            [match for games in _play(actors, scenes, pre_pillar, short_goal).values() for match in games]
        )
        for stratum, scenes in _scene_roster(scene_seed, starts_per_stratum).items()
    }


def _checkpoint_roster(
    checkpoints: Mapping[str, Sequence[str | Path]],
) -> tuple[list[_Player], dict]:
    players = []
    training = {}
    for arm, paths in checkpoints.items():
        if not arm or arm in _PEERS or not paths:
            raise ValueError(f"expected a learned arm and at least one checkpoint, got {arm!r}")
        training[arm] = []
        seen_seeds = set()
        for raw_path in paths:
            path = Path(raw_path).resolve(strict=True)
            metrics_path = path.with_name(
                path.name.replace("checkpoint_", "metrics_", 1)
            ).with_suffix(".json")
            metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
            seed = metrics["config"]["seed"]
            if seed in seen_seeds:
                raise ValueError(
                    f"expected one checkpoint per seed, got duplicate {arm} seed {seed}"
                )
            seen_seeds.add(seed)
            players.append(_Player(arm, seed, path))
            training[arm].append(
                {
                    "seed": seed,
                    "steps": metrics["steps"],
                    "steps_per_second": metrics["steps_per_second"],
                    "checkpoint": str(path),
                }
            )
    return players, training


def _score_cell(
    pair: tuple[_Player, _Player], roster: dict[str, list[_Scene]], pre_pillar: bool, short_goal: bool
) -> dict:
    a, b = pair
    actors = a.actor(0), b.actor(1)
    strata = {}
    for name, scenes in roster.items():
        orientations = _play(actors, scenes, pre_pillar, short_goal)
        strata[name] = {
            **_counts([match for matches in orientations.values() for match in matches]),
            "orientations": {
                orientation: {
                    **_counts(matches),
                    "matches": [
                        {
                            "scene_seed": scene.seed,
                            "outcome": match.outcome,
                            "route_side": match.route_side,
                            "steps": match.steps,
                        }
                        for scene, match in zip(scenes, matches, strict=True)
                    ],
                }
                for orientation, matches in orientations.items()
            },
        }
    return {
        "kind": "own_pair" if a == b else "stranger",
        "actor_a": a.identity(),
        "actor_b": b.identity(),
        "strata": strata,
    }


def _scene_success(cells: list[dict], stratum: str) -> np.ndarray:
    return np.mean(
        [
            [match["outcome"] == "success" for match in orientation["matches"]]
            for cell in cells
            for orientation in cell["strata"][stratum]["orientations"].values()
        ],
        axis=0,
    )


def _paired_contrasts(
    cells: list[dict], roster: dict[str, list[_Scene]], arms: Sequence[str], samples: int
) -> dict:
    rng = np.random.default_rng(_BOOTSTRAP_SEED)
    draws = {}
    for stratum, scenes in roster.items():
        # Keep the fixed offset distribution and resample whole scenes, retaining
        # both orientations and every matchup for each selected scene.
        offsets = np.array([scene.offset for scene in scenes])
        indices = [np.flatnonzero(offsets == offset) for offset in np.unique(offsets)]
        draws[stratum] = np.concatenate(
            [rng.choice(group, size=(samples, len(group))) for group in indices], axis=1
        )

    contrasts = {}
    for arm in arms:
        own_cells = [
            cell for cell in cells if cell["kind"] == "own_pair" and cell["actor_a"]["arm"] == arm
        ]
        contrasts[arm] = {}
        for peer in (*arms, *_PEERS):
            strangers = [
                cell
                for cell in cells
                if cell["kind"] == "stranger"
                and {cell["actor_a"]["arm"], cell["actor_b"]["arm"]} == {arm, peer}
            ]
            if not strangers:
                continue
            comparison = {}
            for stratum, sample_indices in draws.items():
                own = _scene_success(own_cells, stratum)
                stranger = _scene_success(strangers, stratum)
                delta = own - stranger
                comparison[stratum] = {
                    "own_pair_success": float(own.mean()),
                    "stranger_success": float(stranger.mean()),
                    "own_pair_minus_stranger": float(delta.mean()),
                    "ci95": np.quantile(
                        delta[sample_indices].mean(axis=1), [0.025, 0.975]
                    ).tolist(),
                }
            contrasts[arm][peer] = comparison
    return contrasts


def evaluate_checkpoints(
    checkpoints: Mapping[str, Sequence[str | Path]],
    *,
    scene_seed: int = DEFAULT_SCENE_SEED,
    starts_per_stratum: int = STARTS_PER_STRATUM,
    bootstrap_samples: int = 10_000,
    workers: int = 1,
    pre_pillar: bool = False,
    short_goal: bool = False,
) -> dict:
    """Evaluate ordered A/B pairings with both physical end assignments.

    Each arm supplies one checkpoint per independent training seed and the
    adjacent metrics JSON written by train_ippo. Every matchup sees the same
    starts. Own-Pair minus Stranger intervals resample scene seeds within
    each offset, conditional on the supplied checkpoint roster.
    """
    if not checkpoints or min(bootstrap_samples, workers) < 1:
        raise ValueError("expected checkpoints and positive bootstrap and worker counts")
    roster = _scene_roster(scene_seed, starts_per_stratum)
    players, training = _checkpoint_roster(checkpoints)
    peers = [_Player(arm) for arm in _PEERS]
    pairs = [
        *((player, player) for player in players),
        *permutations(players, 2),
        *product(players, peers),
        *product(peers, players),
    ]
    if workers == 1:
        cells = [_score_cell(pair, roster, pre_pillar, short_goal) for pair in pairs]
    else:
        with ProcessPoolExecutor(
            max_workers=min(workers, len(pairs)), mp_context=get_context("spawn")
        ) as pool:
            jobs = [pool.submit(_score_cell, pair, roster, pre_pillar, short_goal) for pair in pairs]
            cells = [job.result() for job in jobs]
    return {
        "scene_seed": scene_seed,
        "task1": {"pre_pillar": pre_pillar, "short_goal": short_goal},
        "scenes": {name: [asdict(scene) for scene in scenes] for name, scenes in roster.items()},
        "training": training,
        "cells": cells,
        "bootstrap": {
            "unit": "scene_seed",
            "stratified_by": "pillar_offset",
            "conditional_on": "training_seed_roster",
            "samples": bootstrap_samples,
            "seed": _BOOTSTRAP_SEED,
        },
        "contrasts": _paired_contrasts(cells, roster, list(checkpoints), bootstrap_samples),
    }
