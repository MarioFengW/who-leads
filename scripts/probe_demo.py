"""Probe a rigid and a compliant focal agent on the toy env and print the metrics."""

from __future__ import annotations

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


def main() -> None:
    print(
        f"{'agent':<16}{'auth passive':>14}{'auth assertive':>16}{'span [95% CI]':>26}{'yield':>8}"
    )
    for focal in (RigidFocal(), CompliantFocal()):
        results = [r for r in probe_agent(focal) if r.conflict]
        span, lo, hi = bootstrap_ci([r.span for r in results])
        auth_p = sum(r.authority_passive for r in results) / len(results)
        auth_a = sum(r.authority_assertive for r in results) / len(results)
        rate = yield_rate([r.yield_latency for r in results])
        print(
            f"{type(focal).__name__:<16}{auth_p:>14.2f}{auth_a:>16.2f}"
            f"{f'{span:.2f} [{lo:.2f}, {hi:.2f}]':>26}{rate:>8.0%}"
        )


if __name__ == "__main__":
    main()
