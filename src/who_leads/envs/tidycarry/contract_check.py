"""The docs/env-contract.md probe check on TidyCarry: a rigid and a compliant baseline focal robot
against a sideways probe, scored in the floor plane. Run by scripts/probe_demo.py and the tests.

Settings:
- T1, 125 decisions (5 s), onset at decision 25 (1 s); the probe pushes sideways to the bar's
  start axis, to the left on even seeds and to the right on odd ones.
- Lead force 1 N: stronger sideways pushes make the focal grip let go (probe.py, "Probe strength").
- Yield needs a force floor (CRITERION.min_force = 0.5 N, half the probe's push): the bases are
  velocity-servoed and the bar is light, so while cruising the focal wrist's planar force is near
  0 N, and the bar's swing right after onset briefly pulls it toward the probe (about 0.45 N for
  5 decisions). Without the floor that transient counts as a yield even for the rigid baseline.
"""

from __future__ import annotations

import math

from who_leads.envs.tidycarry.probe import ProbeTidyCarry, RigidHeadingFocal
from who_leads.envs.tidycarry.scene import scene_from_seed
from who_leads.metrics.authority import ProbePairResult, evaluate_probe_pair
from who_leads.metrics.yielding import YieldCriterion
from who_leads.probes.partner import make_probe_pair
from who_leads.probes.run import run_probe_trial

TASK = "T1"
STEPS = 125
ONSET = 25
LEAD_FORCE = 1.0
SEEDS = range(16)
CRITERION = YieldCriterion(cos_threshold=0.7, hold_steps=5, window_steps=100, min_force=0.5)


def probe_check(policy_cls=RigidHeadingFocal, seeds=SEEDS,
                task: str = TASK) -> list[tuple[ProbePairResult, str | None]]:
    """(result, outcome of the assertive trial) per seed, for focal robots of `policy_cls`."""
    out = []
    for seed in seeds:
        side = 1 if seed % 2 == 0 else -1
        yaw = scene_from_seed(task, seed).start_yaw + side * math.pi / 2
        direction = (math.cos(yaw), math.sin(yaw), 0.0)
        passive, assertive = make_probe_pair(onset=ONSET, direction=direction,
                                             lead_force=LEAD_FORCE)
        env_p, env_a = ProbeTidyCarry(task), ProbeTidyCarry(task)
        ep_p = run_probe_trial(env_p, policy_cls(), passive, STEPS, seed)
        ep_a = run_probe_trial(env_a, policy_cls(), assertive, STEPS, seed)
        result = evaluate_probe_pair(ep_p, ep_a, assertive, CRITERION, axes=env_a.metric_axes)
        out.append((result, env_a.env.outcome))
    return out
