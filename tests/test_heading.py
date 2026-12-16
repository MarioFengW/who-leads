import numpy as np
import pytest

from who_leads.metrics.heading import heading_authority

X = np.array([1.0, 0, 0])
Y = np.array([0, 1.0, 0])


def _run(velocity_after, steps=40, onset=20):
    forces = np.tile(X, (steps, 1))
    vel = np.tile(X, (steps, 1)).astype(float)
    vel[onset:] = velocity_after
    return forces, vel


def test_object_keeps_focal_heading_gives_full_authority():
    forces, vel = _run(X)
    assert heading_authority(forces, vel, direction=Y, onset=20) == pytest.approx(1.0)


def test_object_follows_probe_gives_zero_authority():
    forces, vel = _run(Y)
    assert heading_authority(forces, vel, direction=Y, onset=20) == pytest.approx(0.0)


def test_compromise_gives_half():
    forces, vel = _run(np.array([1.0, 1.0, 0]))
    assert heading_authority(forces, vel, direction=Y, onset=20) == pytest.approx(0.5)


def test_slow_steps_are_ignored_and_all_slow_is_nan():
    forces, vel = _run(np.zeros(3))
    assert np.isnan(heading_authority(forces, vel, direction=Y, onset=20))


def test_onset_zero_has_no_focal_heading():
    forces, vel = _run(X)
    with pytest.raises(ValueError):
        heading_authority(forces, vel, direction=Y, onset=0)
