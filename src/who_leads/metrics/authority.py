"""Adaptive authority span: lead when the partner is passive, yield when it is assertive.

span = heading authority of the focal agent with a passive probe
     - heading authority of the focal agent with an assertive probe

With a coupled object even a rigid agent loses part of its heading to an assertive
partner (the motion is a force compromise), so read the span by comparison, not
against a fixed cut: a yielding agent has a larger span and a lower assertive
authority than a rigid one under the same probes. Close to 1: it keeps its heading
with a passive partner and fully gives way to an assertive one.
Effort shares are reported alongside: they say who does the work, not who decides.
"""

from __future__ import annotations

from dataclasses import dataclass

from who_leads.metrics.effort import conflict_ratio, effort_share, work_split
from who_leads.metrics.heading import heading_authority
from who_leads.metrics.yielding import YieldCriterion, is_conflict_trial, yield_latency
from who_leads.probes.partner import ProbePartner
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


def _after(ep: Episode, onset: int):
    return work_split(ep.forces[onset:], ep.object_velocity[onset:], ep.dt)


def _authority(ep: Episode, probe: ProbePartner) -> float:
    return heading_authority(ep.forces[:, FOCAL], ep.object_velocity, probe.direction, probe.onset)


def evaluate_probe_pair(
    passive_ep: Episode, assertive_ep: Episode, probe: ProbePartner, criterion: YieldCriterion
) -> ProbePairResult:
    """Score one paired trial (same seed, same start) after the probe's onset."""
    focal_forces = assertive_ep.forces[:, FOCAL]
    auth_p, auth_a = _authority(passive_ep, probe), _authority(assertive_ep, probe)
    split_p, split_a = _after(passive_ep, probe.onset), _after(assertive_ep, probe.onset)
    return ProbePairResult(
        authority_passive=auth_p,
        authority_assertive=auth_a,
        span=authority_span(auth_p, auth_a),
        yield_latency=yield_latency(focal_forces, probe.direction, probe.onset, criterion),
        conflict=is_conflict_trial(focal_forces, probe.direction, probe.onset, criterion),
        share_passive=effort_share(split_p, FOCAL),
        share_assertive=effort_share(split_a, FOCAL),
        conflict_ratio_assertive=conflict_ratio(split_a),
    )
