import numpy as np
import pytest

from who_leads.metrics.stats import bootstrap_ci, paired_bootstrap_ci


def test_bootstrap_ci_contains_mean():
    x = np.random.default_rng(0).normal(0.5, 0.1, size=200)
    mean, lo, hi = bootstrap_ci(x, n_boot=2000, seed=1)
    assert lo < mean < hi
    assert mean == pytest.approx(x.mean())


def test_paired_bootstrap_detects_shift():
    rng = np.random.default_rng(0)
    a = rng.normal(0, 1, size=300)
    b = a + 0.5 + rng.normal(0, 0.1, size=300)
    diff, lo, hi = paired_bootstrap_ci(a, b, n_boot=2000, seed=1)
    assert diff == pytest.approx(0.5, abs=0.05)
    assert lo > 0


def test_paired_requires_equal_length():
    with pytest.raises(ValueError):
        paired_bootstrap_ci([1, 2], [1, 2, 3])


def test_bootstrap_is_deterministic_with_seed():
    x = [0.1, 0.4, 0.9, 0.3]
    assert bootstrap_ci(x, seed=3) == bootstrap_ci(x, seed=3)
