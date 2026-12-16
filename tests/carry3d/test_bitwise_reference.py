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


def test_compiled_substeps_are_active_when_numba_is_installed():
    """The speed path must not fall back silently: with numba importable the engine is on."""
    pytest.importorskip("numba")
    from cocarry import _fastphys

    if _fastphys.DISABLED_REASON == "COCARRY_FAST=0":
        pytest.skip("COCARRY_FAST=0 set")
    assert _fastphys.ENGINE is not None, _fastphys.DISABLED_REASON


@pytest.mark.parametrize("case", ["op_softcontact_timeobs_hold_goal", "corridor_goal", "core_pillar"])
def test_numpy_path_still_matches_reference(case, monkeypatch):
    """The numpy sub-step loop (the fallback) also reproduces the reference."""
    from cocarry import _fastphys

    monkeypatch.setattr(_fastphys, "ENGINE", None)
    ref = {k: v for k, v in np.load(bh.REFERENCE).items() if k.startswith(case + "/")}
    bad = bh.compare(ref, bh.record_all([case]))
    assert not bad, "\n".join(bad)
