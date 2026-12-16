"""Run one probe trial on any environment that follows the ProbeableCarryEnv contract."""

from __future__ import annotations

from who_leads.envs.base import FocalPolicy, ProbeableCarryEnv
from who_leads.probes.partner import ProbePartner
from who_leads.types import Episode


def run_probe_trial(
    env: ProbeableCarryEnv, focal: FocalPolicy, probe: ProbePartner, steps: int, seed: int
) -> Episode:
    state = env.reset(seed)
    records = []
    for _ in range(steps):
        action = focal.act(state)
        probe_force = probe.force(state.step, state.object_velocity)
        state, record, done = env.step(action, probe_force)
        records.append(record)
        if done:
            break
    return Episode.from_records(records)
