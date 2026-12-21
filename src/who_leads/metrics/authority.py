"""Adaptive authority span: lead when the partner is passive, yield when it is assertive.

span = heading authority of the focal agent with a passive probe
     - heading authority of the focal agent with an assertive probe

With a coupled object even a rigid agent loses part of its heading to an assertive
partner (the motion is a force compromise), so read the span by comparison, not
against a fixed cut: a yielding agent has a larger span and a lower assertive
authority than a rigid one under the same probes. Close to 1: it keeps its heading
with a passive partner and fully gives way to an assertive one.
Effort shares are reported alongside: they say who does the work, not who decides.

`axes` picks the components scored (forces, velocity and the probe direction alike); None = all.
Use the env's `metric_axes` when it has one: on a carry env whose wrists hold the object up,
the vertical force is mostly weight support and would hide the floor-plane heading.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from who_leads.metrics.effort import conflict_ratio, effort_share, work_split
from who_leads.metrics.heading import heading_authority
from who_leads.metrics.yielding import YieldCriterion, is_conflict_trial, yield_latency
from who_leads.probes.partner import ProbePartner, SwitchProbePartner
from who_leads.types import FOCAL, Episode


@dataclass(frozen=True)
class ProbePairResult:
    authority_passive: float
    authority_assertive: float
    span: float
    yield_latency: int | None  # in the assertive trial
    conflict: bool  # False: focal already went the probe's way, trial uninformative
    share_passive: float
    share_assertive: float
    conflict_ratio_assertive: float


def authority_span(authority_passive: float, authority_assertive: float) -> float:
    return authority_passive - authority_assertive


def _project(ep: Episode, direction, axes: Sequence[int] | None):
    """(forces, velocity, direction) restricted to `axes` (all when None)."""
    d = np.asarray(direction, dtype=float)
    if axes is None:
        return ep.forces, ep.object_velocity, d
    ax = list(axes)
    return ep.forces[..., ax], ep.object_velocity[:, ax], d[ax]


def _after(ep: Episode, onset: int, axes: Sequence[int] | None):
    f, v, _ = _project(ep, (0.0, 0.0, 0.0), axes)
    return work_split(f[onset:], v[onset:], ep.durations()[onset:])


def _authority(ep: Episode, probe: ProbePartner, axes: Sequence[int] | None) -> float:
    f, v, d = _project(ep, probe.direction, axes)
    return heading_authority(f[:, FOCAL], v, d, probe.onset)


def evaluate_probe_pair(
    passive_ep: Episode,
    assertive_ep: Episode,
    probe: ProbePartner,
    criterion: YieldCriterion,
    axes: Sequence[int] | None = None,
) -> ProbePairResult:
    """Score one paired trial (same seed, same start) after the probe's onset, on `axes`."""
    forces_a, _, direction = _project(assertive_ep, probe.direction, axes)
    if not np.any(direction):
        raise ValueError(f"the probe direction has no component on axes {axes}")
    focal_forces = forces_a[:, FOCAL]
    auth_p, auth_a = _authority(passive_ep, probe, axes), _authority(assertive_ep, probe, axes)
    split_p = _after(passive_ep, probe.onset, axes)
    split_a = _after(assertive_ep, probe.onset, axes)
    return ProbePairResult(
        authority_passive=auth_p,
        authority_assertive=auth_a,
        span=authority_span(auth_p, auth_a),
        yield_latency=yield_latency(focal_forces, direction, probe.onset, criterion),
        conflict=is_conflict_trial(focal_forces, direction, probe.onset, criterion),
        share_passive=effort_share(split_p, FOCAL),
        share_assertive=effort_share(split_a, FOCAL),
        conflict_ratio_assertive=conflict_ratio(split_a),
    )


@dataclass(frozen=True)
class SwitchProbeResult:
    yield_latency_first: int | None
    yield_latency_second: int | None
    conflict_first: bool
    conflict_second: bool
    authority_first: float
    authority_second: float


def evaluate_switch_probe(
    switch_ep: Episode,
    probe: SwitchProbePartner,
    criterion: YieldCriterion,
    axes: Sequence[int] | None = None,
) -> SwitchProbeResult:
    """Score both phases of a mid-episode ``SwitchProbePartner`` trial."""
    f1, v1, d1 = _project(switch_ep, probe.direction_first, axes)
    f2, v2, d2 = _project(switch_ep, probe.direction_second, axes)
    if not np.any(d1) or not np.any(d2):
        raise ValueError(f"switch probe directions must have components on axes {axes}")
    sw = min(probe.switch_step, len(f1))
    focal_f1 = f1[:sw, FOCAL]
    focal_f2 = f2[:, FOCAL]
    return SwitchProbeResult(
        yield_latency_first=yield_latency(focal_f1, d1, probe.onset, criterion),
        yield_latency_second=yield_latency(focal_f2, d2, probe.switch_step, criterion),
        conflict_first=is_conflict_trial(focal_f1, d1, probe.onset, criterion),
        conflict_second=is_conflict_trial(focal_f2, d2, probe.switch_step, criterion),
        authority_first=heading_authority(focal_f1, v1[:sw], d1, probe.onset),
        authority_second=heading_authority(focal_f2, v2, d2, probe.switch_step),
    )
