"""Contract the 3D environment must meet to be probed and measured (env slot).

The real 3D environment is not in this repo yet. Any environment that implements
this protocol works with `who_leads.probes` and `who_leads.metrics` unchanged.
`envs/toy.py` is a reference implementation used by the tests.
"""

from __future__ import annotations

from typing import Protocol

import numpy as np

from who_leads.types import CarryState, StepRecord


class ProbeableCarryEnv(Protocol):
    dt: float

    def reset(self, seed: int) -> CarryState:
        """Start an episode; the same seed must give the same start state."""
        ...

    def step(
        self, focal_action: np.ndarray, probe_force: np.ndarray
    ) -> tuple[CarryState, StepRecord, bool]:
        """Apply the focal policy's action and the probe's force (world frame, at the
        partner's grasp). Return the next state, the forces both agents actually put
        into the object this step, and whether the episode ended."""
        ...


class FocalPolicy(Protocol):
    def act(self, state: CarryState) -> np.ndarray: ...
