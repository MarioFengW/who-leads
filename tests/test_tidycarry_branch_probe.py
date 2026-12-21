"""pf_branch_probe.py (astra's C1 probe, the gate of who-leads PROPOSAL B4)."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts" / "tidycarry"))
import pf_branch_probe as bp  # noqa: E402
from test_tidycarry_speed import _partner  # noqa: E402


def test_branch_sets():
    full = bp.branches("full", 0.12)
    assert len(full) == 27 and full[0] == (0.0, 0.0, 0.0) and len(set(full)) == 27
    assert all(x in (-0.12, 0.0, 0.12) for b in full for x in b)
    assert [sum(x != 0 for x in b) for b in full] == sorted(sum(x != 0 for x in b) for b in full)
    axes = bp.branches("axes", 0.12)
    assert len(axes) == 7 and axes[0] == (0.0, 0.0, 0.0)
    assert all(sum(x != 0 for x in b) == 1 for b in axes[1:])
    with pytest.raises(SystemExit):
        bp.branches("some", 0.12)


def test_speed_edges():
    assert bp.speed_edges("0.3,0.1", []) == [0.1, 0.3]
    assert bp.speed_edges("q4", [0.1, 0.2, 0.3, 0.4, 0.5]) == [0.2, 0.3, 0.4]
    assert bp.speed_edges("q1", [0.1, 0.2]) == [] and bp.speed_edges("", []) == []
    with pytest.raises(SystemExit):
        bp.speed_edges("q0", [])


def _row(root, split, speed, success):
    return {"root": root, "split": split, "speed": speed, "success": list(success)}


OFFS = [(0, 0, 0), (0.12, 0, 0), (-0.12, 0, 0)]


def test_a_common_brake_is_found_and_tested_on_the_other_half():
    rows = []
    for root in (0, 1):
        for split in ("fit", "test"):
            for _ in range(10):  # fast arrivals: braking (-x) saves them
                rows.append(_row(root, split, 0.4, (0, 0, 1)))
            for _ in range(10):  # slow arrivals: fine as they are, braking does nothing
                rows.append(_row(root, split, 0.1, (1, 1, 1)))
    res = bp.fit_and_test(rows, OFFS, "0.25", ["a", "b"])
    assert [b["branch"] for b in res["bins"]] == [[0, 0, 0], [-0.12, 0, 0]]
    assert res["common_gain"] == 0.5 and res["per_root_gain"] == {"a": 0.5, "b": 0.5}
    assert res["oracle_gain"] == 0.5 and res["read"] == "brake_missing"


def test_a_root_hurt_by_more_than_5_points_blocks_the_common_read():
    rows = []
    for split in ("fit", "test"):
        rows += [_row(0, split, 0.4, (0, 1, 0))] * 10
        rows += [_row(1, split, 0.4, (1, 0, 1))] * (4 if split == "fit" else 10)
    res = bp.fit_and_test(rows, OFFS, "q1", ["a", "b"])
    assert res["bins"][0]["branch"] == [0.12, 0, 0]
    assert res["per_root_gain"]["b"] == -1.0 and res["read"] == "oracle_only"


def test_oracle_only_and_no_gain():
    # half the arrivals want each side: the common change wins half, the oracle all
    rows = []
    for split in ("fit", "test"):
        for k in range(20):
            rows.append(_row(0, split, 0.3, (0, 1, 0) if k % 2 else (0, 0, 1)))
    res = bp.fit_and_test(rows, OFFS, "q1", ["a"])
    assert res["common_gain"] == 0.5 and res["oracle_gain"] == 1.0  # one side wins half
    rows = [_row(0, s, 0.3, (1, 1, 1)) for s in ("fit", "test") for _ in range(8)]
    res = bp.fit_and_test(rows, OFFS, "q1", ["a"])
    assert res["bins"][0]["branch"] == [0, 0, 0] and res["read"] == "no_gain"
    rows = [_row(0, "fit", 0.3, (0, 0, 0))] * 4 + [
        _row(0, "test", 0.3, (0, 1, 0) if k % 4 == 0 else (0, 0, 0)) for k in range(8)]
    res = bp.fit_and_test(rows, OFFS, "q1", ["a"])
    assert res["common_gain"] == 0.0 and res["oracle_gain"] == 0.25 and res["read"] == "oracle_only"


def test_probe_smoke(tmp_path):
    """Tiny random robots; --arrive 50 makes the first decision an arrival. The zero branch
    reproduces every trip, and the read is one of the three."""
    pytest.importorskip("stable_baselines3")
    m = _partner(tmp_path / "m", (5, 5), 1)
    p1, p2 = _partner(tmp_path / "p1", (0, 0), 2), _partner(tmp_path / "p2", (5, 5), 3)
    out = tmp_path / "bp.json"
    bp.main([str(out), "--model", f"m={m}", "--pool", f"a={p1},b={p2}", "--per-root", "8",
             "--arrive", "50", "--branches", "axes", "--kind", "empty-short", "--hold", "3"])
    j = json.loads(out.read_text())
    assert j["arrivals"] == 16 and j["replay_exact"] == 16 and j["read"] in (
        "brake_missing", "oracle_only", "no_gain")
    rows = j["rows"]
    assert all(len(r["success"]) == 7 and r["arrival_decision"] == 1 for r in rows)
    for k in (0, 1):  # every (seat, mirror) cell: 2 arrivals, one fit, one test
        cells = {}
        for r in rows:
            if r["root"] == k:
                cells.setdefault((r["robot_seat"], r["mirrored"]), []).append(r["split"])
        assert len(cells) == 4 and all(sorted(v) == ["fit", "test"] for v in cells.values())
    assert np.all([r["outcomes"][0] == r["original"]["outcome"] for r in rows])
    with pytest.raises(SystemExit):
        bp.main([str(out), "--model", f"m={m}", "--pool", f"a={p1}", "--per-root", "12"])
    with pytest.raises(SystemExit):
        bp.main([str(out), "--model", f"m={m}", "--pool", f"a={p1}", "--kind", "goal-approach"])
