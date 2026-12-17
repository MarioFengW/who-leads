"""Probe rigid and compliant focal agents and print the metrics.

Two parts:
1. the point-mass toy env (rigid and compliant reference agents);
2. the env-contract check (docs/env-contract.md) on the TidyCarry env: its rigid baseline
   (RigidHeadingFocal, fixed world heading, ignores the partner) and a compliant one
   (FollowBarFocal, turns toward where the bar moves) against a sideways probe, scored in the
   floor plane. Expected: the rigid one never yields and keeps most of its heading; the compliant
   one yields and loses it. Settings and why: src/who_leads/envs/tidycarry/contract_check.py.
"""

from __future__ import annotations

from who_leads.envs.tidycarry import contract_check
from who_leads.envs.tidycarry.probe import FollowBarFocal, RigidHeadingFocal
from who_leads.envs.toy import CompliantFocal, PointMassCarry, RigidFocal
from who_leads.metrics.authority import evaluate_probe_pair
from who_leads.metrics.stats import bootstrap_ci
from who_leads.metrics.yielding import YieldCriterion, yield_rate
from who_leads.probes.partner import make_probe_pair
from who_leads.probes.run import run_probe_trial

STEPS = 200
ONSET = 50
SEEDS = range(20)
CRITERION = YieldCriterion(cos_threshold=0.7, hold_steps=5, window_steps=100)


def probe_agent(focal) -> list:
    passive, assertive = make_probe_pair(onset=ONSET, direction=(0.0, 1.0, 0.0), lead_force=6.0)
    return [
        evaluate_probe_pair(
            run_probe_trial(PointMassCarry(), focal, passive, STEPS, seed),
            run_probe_trial(PointMassCarry(), focal, assertive, STEPS, seed),
            assertive,
            CRITERION,
        )
        for seed in SEEDS
    ]


def print_row(name: str, results) -> None:
    span, lo, hi = bootstrap_ci([r.span for r in results])
    auth_p = sum(r.authority_passive for r in results) / len(results)
    auth_a = sum(r.authority_assertive for r in results) / len(results)
    rate = yield_rate([r.yield_latency for r in results])
    print(
        f"{name:<20}{auth_p:>14.2f}{auth_a:>16.2f}"
        f"{f'{span:.2f} [{lo:.2f}, {hi:.2f}]':>26}{rate:>8.0%}"
    )


def main() -> None:
    header = (f"{'agent':<20}{'auth passive':>14}{'auth assertive':>16}{'span [95% CI]':>26}"
              f"{'yield':>8}")
    print("Point-mass toy env")
    print(header)
    for focal in (RigidFocal(), CompliantFocal()):
        print_row(type(focal).__name__, [r for r in probe_agent(focal) if r.conflict])
    c = contract_check
    print(f"\nTidyCarry {c.TASK}, env-contract check, {c.LEAD_FORCE:g} N sideways, floor plane")
    print(header)
    notes = []
    for policy_cls in (RigidHeadingFocal, FollowBarFocal):
        checked = c.probe_check(policy_cls)
        results = [r for r, _ in checked if r.conflict]
        print_row(policy_cls.__name__, results)
        outcomes = [str(o) for _, o in checked]
        counts = ", ".join(f"{o} {outcomes.count(o)}" for o in dict.fromkeys(outcomes))
        notes.append(f"{policy_cls.__name__}: conflict trials {len(results)}/{len(checked)}; "
                     f"assertive-trial outcomes: {counts}")
    print("\n".join(notes))


if __name__ == "__main__":
    main()
