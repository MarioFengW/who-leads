import numpy as np
import pytest

from who_leads.probes.partner import ProbePartner, make_probe_pair

Y = (0.0, 1.0, 0.0)


def test_assertive_leads_after_onset():
    probe = ProbePartner(mode="assertive", onset=10, direction=Y, lead_force=4.0)
    f = probe.force(step=12, object_velocity=np.array([1.0, 0, 0]))
    assert f == pytest.approx([0.0, 4.0, 0.0])


def test_both_modes_follow_before_onset():
    vel = np.array([2.0, 0, 0])
    for mode in ("assertive", "passive"):
        probe = ProbePartner(mode=mode, onset=10, direction=Y, follow_gain=0.5)
        assert probe.force(step=3, object_velocity=vel) == pytest.approx([1.0, 0, 0])


def test_passive_never_initiates():
    probe = ProbePartner(mode="passive", onset=10, direction=Y, follow_gain=0.5)
    f = probe.force(step=50, object_velocity=np.array([1.0, 0, 0]))
    assert f[1] == pytest.approx(0.0)


def test_direction_is_normalised():
    probe = ProbePartner(mode="assertive", onset=0, direction=(0.0, 3.0, 0.0), lead_force=2.0)
    assert np.linalg.norm(probe.force(step=0, object_velocity=np.zeros(3))) == pytest.approx(2.0)


def test_zero_direction_rejected():
    with pytest.raises(ValueError):
        ProbePartner(mode="assertive", onset=0, direction=(0.0, 0.0, 0.0))


def test_unknown_mode_rejected():
    with pytest.raises(ValueError):
        ProbePartner(mode="stubborn", onset=0, direction=Y)


def test_pair_shares_onset_and_direction():
    passive, assertive = make_probe_pair(onset=20, direction=Y, lead_force=3.0)
    assert (passive.mode, assertive.mode) == ("passive", "assertive")
    assert passive.onset == assertive.onset == 20
    assert passive.direction == assertive.direction
