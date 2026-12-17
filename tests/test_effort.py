import numpy as np
import pytest

from who_leads.metrics.effort import conflict_ratio, effort_share, work_split


def _forces(focal, partner, steps=10):
    return np.tile(np.array([focal, partner], dtype=float), (steps, 1, 1))


def test_both_push_with_motion_split_evenly():
    forces = _forces([1, 0, 0], [1, 0, 0])
    vel = np.tile([1.0, 0, 0], (10, 1))
    split = work_split(forces, vel, dt=0.1)
    assert split.useful == pytest.approx([1.0, 1.0])
    assert split.opposing == pytest.approx([0.0, 0.0])
    assert effort_share(split, agent=0) == pytest.approx(0.5)
    assert conflict_ratio(split) == pytest.approx(0.0)


def test_leader_does_all_useful_work():
    forces = _forces([2, 0, 0], [0, 0, 0])
    vel = np.tile([1.0, 0, 0], (10, 1))
    split = work_split(forces, vel, dt=0.1)
    assert effort_share(split, agent=0) == pytest.approx(1.0)
    assert effort_share(split, agent=1) == pytest.approx(0.0)


def test_opposing_force_counts_as_conflict():
    forces = _forces([3, 0, 0], [-1, 0, 0])
    vel = np.tile([1.0, 0, 0], (10, 1))
    split = work_split(forces, vel, dt=0.1)
    assert split.opposing == pytest.approx([0.0, 1.0])
    assert conflict_ratio(split) == pytest.approx(1.0 / 4.0)


def test_no_motion_gives_nan_share():
    forces = _forces([1, 0, 0], [-1, 0, 0])
    vel = np.zeros((10, 3))
    split = work_split(forces, vel, dt=0.1)
    assert np.isnan(effort_share(split, agent=0))
    assert np.isnan(conflict_ratio(split))


def test_shape_mismatch_raises():
    with pytest.raises(ValueError):
        work_split(np.zeros((5, 2, 3)), np.zeros((4, 3)), dt=0.1)


def test_per_step_durations_weight_the_work():
    # a shorter last step (episode ended inside it) does proportionally less work
    forces = np.zeros((3, 2, 3))
    forces[:, 0, 0] = 2.0
    vel = np.tile([1.0, 0.0, 0.0], (3, 1))
    split = work_split(forces, vel, dt=np.array([0.04, 0.04, 0.018]))
    assert split.useful[0] == pytest.approx(2.0 * (0.04 + 0.04 + 0.018))
    assert work_split(forces, vel, dt=0.04).useful[0] == pytest.approx(2.0 * 0.12)


def test_planar_forces_accepted():
    split = work_split(np.ones((4, 2, 2)), np.ones((4, 2)), dt=0.1)
    assert split.useful == pytest.approx([0.8, 0.8])
