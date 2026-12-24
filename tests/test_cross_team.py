"""Checks of the cross-team harness (experiments/cross_team)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments" / "cross_team"))

pytest.importorskip("torch")
pytest.importorskip("stable_baselines3")

import harness as h  # noqa: E402
import stats  # noqa: E402

LUCAS, RYAN = "lucas:LG_G2_s1", "ryan:P3S_s72"
needs_models = pytest.mark.skipif(
    not (h.base.LUCAS_MODELS["LG_G2_s1"].exists() and h.base.RYAN_MODELS["P3S_s72"].exists()),
    reason="shared checkpoints are not on this machine",
)


@pytest.fixture(scope="module")
def scenes():
    from who_leads.envs.tidycarry.scene import scene_from_seed

    return [scene_from_seed("T1", 2000 + i, h.Params()) for i in range(2)]


@pytest.fixture(scope="module")
def intact(scenes):
    return h.play(LUCAS, RYAN, "T1", 2, scenes=scenes)


@needs_models
def test_intact_matches_the_first_cross_team_harness(intact):
    old = h.base._play_ordered_pair(LUCAS, RYAN, 2, scene_mode="seeds2000")
    assert [(t.outcome, t.time, t.side) for t in intact] == [
        (r["outcome"], r["time"], r["chosen_side"]) for r in old
    ]


@needs_models
def test_replaying_the_same_trip_changes_nothing(intact, scenes):
    traces = [t.felt for t in intact]
    feel = (h.replay(traces, 0, 0), h.replay(traces, 1, 0))
    again = h.play(LUCAS, RYAN, "T1", 2, feel=feel, scenes=scenes)
    assert [t.row() for t in again] == [t.row() for t in intact]


@needs_models
def test_swapped_force_changes_the_motion_from_the_other_scene(intact, scenes):
    traces = [t.felt for t in intact]
    feel = (h.replay(traces, 0, 1), h.replay(traces, 1, 1))
    swapped = h.play(LUCAS, RYAN, "T1", 1, feel=feel, scenes=scenes[:1])
    assert not np.array_equal(swapped[0].felt[:20], intact[0].felt[:20])


def test_replacement_touches_only_the_wrench_entries(scenes):
    env = h.TidyCarryEnv("T1", h.Params())
    obs, _ = env.reset(scene=scenes[0])
    _, same, real = h._sense(env, (None, None), 0, 0)
    np.testing.assert_allclose(same, obs, atol=1e-6)
    _, new, _ = h._sense(env, (h.constant(np.full(6, 3.0)), None), 0, 0)
    changed = np.flatnonzero(~np.isclose(new[0], same[0]))
    assert changed.size and set(changed) <= set(range(20, 26))
    np.testing.assert_array_equal(new[1], same[1])
    view = h.robot_view(env.raw_state(), 1)
    np.testing.assert_allclose(h.with_bar_wrench(view, real[1]).wrench, view.wrench, atol=1e-9)


@pytest.mark.parametrize("key", h.FORBIDDEN_KEYS)
def test_reserved_scenes_are_refused(key):
    with pytest.raises(ValueError, match="reserved"):
        h.play(LUCAS, RYAN, "T1", 1, key=key)


def test_replay_repeats_short_recordings():
    rec = np.arange(3 * 2 * 6, dtype=float).reshape(3, 2, 6)
    feel = h.replay([rec, rec + 100], seat=1, shift=1)
    np.testing.assert_array_equal(feel(0, 4, np.zeros(6)), (rec + 100)[1, 1])


def test_oppose_share_counts_only_moving_opposed_commands():
    apart = np.array([[0.3, 0.0], [-0.3, 0.0]])
    along = np.array([[0.3, 0.0], [0.3, 0.1]])
    still = np.array([[0.3, 0.0], [-0.01, 0.0]])
    assert h.oppose_share([apart, along, still, apart], dt=1.0) == 0.5


def test_grid_and_intervals():
    rows = [{"ryan": k, "scene": s, "success": s == 0} for k in "ab" for s in range(4)]
    cells = stats.grid(rows, 4)
    assert cells.shape == (2, 4)
    mean, lo, hi = stats.interval(cells, n_boot=500)
    assert mean == 0.25 and lo <= 0.25 <= hi
    with pytest.raises(ValueError):
        stats.grid(rows[1:], 4)
    m, lo, hi = stats.scene_interval(
        rows, lambda r: float(np.mean([x["success"] for x in r])), n_boot=300
    )
    assert m == 0.25 and lo < hi


def _fake_results(folder, success):
    """Raw files as run.py writes them, with success decided by a rule on the job and scene."""
    import json

    import run

    for job in run.jobs():
        conds = ("intact", "mean_both", "swap_both", "swap_lucas", "swap_ryan")
        trips = {}
        for cond in conds if job["kind"] == "touch" else conds[:1]:
            trips[cond] = []
            for s in range(job["n"]):
                ok = success(job, cond, s)
                rigid = "B640" in job["a"] + job["b"]
                side = (1 if s % 2 else -1) if job["kind"] == "natural" and rigid else 1
                trips[cond].append(
                    {
                        "scene": s,
                        "outcome": "success" if ok else "detach",
                        "success": ok,
                        "time": 9.0,
                        "side": side,
                        "peak_force": 1.0,
                        "oppose_share": 0.1,
                    }
                )
        text = json.dumps({**job, "trips": trips})
        (folder / f"{run.name(job)}.json").write_text(text, encoding="utf-8")


def test_report_applies_the_registered_rules(tmp_path, monkeypatch):
    import analyze
    import run

    def success(job, cond, scene):
        if cond.startswith("swap"):
            return False
        if "B640" in job["a"] + job["b"]:  # W4c fails exactly in the conflict scenes
            return "G2" in job["a"] + job["b"] or scene % 2 == 1
        return job["task"] != "T8"

    _fake_results(tmp_path, success)
    monkeypatch.setattr(run, "RAW", tmp_path)
    monkeypatch.setattr(analyze.stats, "N_BOOT", 200)
    rows = analyze.load()
    assert "Verdict by the rule: **needed**" in "\n".join(analyze.e1(rows))
    e2 = "\n".join(analyze.e2(rows))
    assert "T1: **holds**" in e2 and "T8: **does not hold**" in e2
    e3 = "\n".join(analyze.e3(rows))
    assert "yielding explanation **supported**" in e3
