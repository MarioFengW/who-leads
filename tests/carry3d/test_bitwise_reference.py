"""Speed-work guard: whole fixed-seed episodes reproduce the pre-speed-work reference bit for bit.

The reference (tests/carry3d/data/bitwise_reference.npz) was recorded by tests/carry3d/bitwise_harness.py
from the code before any speed change. Every observation, reward, done flag, outcome, info, MuJoCo state
and telemetry array must be np.array_equal (NaN-aware for floats). Re-record only for an intended change
of behaviour, never to make a speed change pass.
"""
import numpy as np
import pytest

import bitwise_harness as bh


@pytest.mark.parametrize("case", list(bh.CASES))
def test_case_matches_reference_bitwise(case):
    ref = {k: v for k, v in np.load(bh.REFERENCE).items() if k.startswith(case + "/")}
    assert ref, f"no reference arrays for {case}"
    cur = bh.record_all([case])
    bad = bh.compare(ref, cur)
    assert not bad, "\n".join(bad)
