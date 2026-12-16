"""onepost_cross_eval: per-end pgf input built from the shared env row, scene seeds, pair blocks."""

import sys
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, "scripts/carry3d")
import onepost_cross_eval as ce  # noqa: E402

from cocarry import onepost as op  # noqa: E402
from cocarry.env import FRAME_SIZE  # noqa: E402


def _env_row(frames=4, seed=0):
    rows = np.random.default_rng(seed).normal(size=(frames, FRAME_SIZE)).astype(np.float32)
    rows[:, op.GOAL_FRAME_SLOT] = 0.0  # env built without pgf: slot 3 all zeros
    return rows.ravel()


def test_pgf_end_gets_slot_from_its_newest_frame_only():
    row = _env_row()
    out = ce.own_row(SimpleNamespace(post_goal_frame=True, lookahead=False), row).reshape(-1, FRAME_SIZE)
    want = op.post_goal_frame_slot(row.reshape(-1, FRAME_SIZE)[-1])
    np.testing.assert_array_equal(out[-1, op.GOAL_FRAME_SLOT], want)
    assert out[-1, op.GOAL_FRAME_SLOT][0] == 1.0
    np.testing.assert_array_equal(out[:-1], row.reshape(-1, FRAME_SIZE)[:-1])  # older frames untouched
    rest = np.ones(FRAME_SIZE, bool)
    rest[op.GOAL_FRAME_SLOT] = False
    np.testing.assert_array_equal(out[-1, rest], row.reshape(-1, FRAME_SIZE)[-1, rest])


def test_plain_end_row_unchanged_and_bad_rows_refused():
    row = _env_row()
    plain = SimpleNamespace(post_goal_frame=False, lookahead=False)
    np.testing.assert_array_equal(ce.own_row(plain, row), row)
    dirty = row.copy().reshape(-1, FRAME_SIZE)
    dirty[0, op.GOAL_FRAME_SLOT.start] = 1.0
    with pytest.raises(ValueError):
        ce.own_row(plain, dirty.ravel())
    with pytest.raises(ValueError):
        ce.own_row(SimpleNamespace(post_goal_frame=False, lookahead=True), row)


def test_pgf_matches_pairenv_training_rows():
    """The pgf slot written per end equals what PairEnv(post_goal_frame=True) puts in the newest frame."""
    from sb3_pair import PairEnv

    sc = op.eval_scenes(2, key=123)[0]
    kw = dict(info_mode="both", task="onepost", start_goal=sc.as_tuple())
    plain = PairEnv(5, 4.8, 0.25, 1.0, **kw).reset()[0]
    pgf = PairEnv(5, 4.8, 0.25, 1.0, post_goal_frame=True, **kw).reset()[0]
    agent = SimpleNamespace(post_goal_frame=True, lookahead=False)
    for end in range(2):
        mine = ce.own_row(agent, plain[end]).reshape(-1, FRAME_SIZE)[-1]
        np.testing.assert_allclose(mine, pgf[end].reshape(-1, FRAME_SIZE)[-1], atol=1e-6)


def test_scene_seeds_and_blocks():
    sl = ce.scene_list(123, 3, 2)
    assert [k for k, _ in sl] == [0, 2, 4, 1, 3]
    assert [sc.label for _, sc in sl] == ["BLOCKED"] * 3 + ["CLEAR"] * 2
    b = ce.blocks(["A", "B", "C"], ["self", "cross"])
    assert b[:3] == [("A", "A"), ("B", "B"), ("C", "C")] and len(b) == 3 + 6
    assert len(set(b)) == len(b) and ("A", "B") in b and ("B", "A") in b and ("C", "B") in b
    assert ce.blocks(["A", "B", "C"], ["cross"], only=["A,C"]) == [("A", "C"), ("C", "A")]
