"""Skips for ported co-carry-lab tests whose helper scripts were not carried over.

The test files are byte-identical to co-carry-lab dev/onepost 53ba837 apart from paths, so these
tests are skipped here instead of edited.
"""

import pytest

_NOT_CARRIED = {
    "test_doorway_train.py::test_throughput_cli_smoke":
        "scripts/doorway/bench_throughput.py (in-house trainer benchmark) not carried",
    "test_doorway_train.py::test_training_cli_fresh_ignores_previous_configuration":
        "scripts/doorway/train_doorway.py (legacy in-house Doorway trainer) not carried",
    "test_doorway_train.py::test_scripted_headroom_cli_smoke":
        "scripts/doorway/scripted_headroom.py (Doorway-only scripted check) not carried",
    "test_onepost.py::test_stall_summary_speed_and_window_use_decisions":
        "docs/runs-dec15/one-post-floor/tools/stall.py (one-off run analysis) not carried",
    "test_onepost.py::test_postmove_gate_check_rejects_wrong_provenance_and_outcome_mismatch":
        "docs/runs-dec15/one-post-floor/tools/postmove.py (one-off run analysis) not carried",
}


def pytest_collection_modifyitems(config, items):
    for item in items:
        key = f"{item.path.name}::{item.name}"
        if key in _NOT_CARRIED:
            item.add_marker(pytest.mark.skip(reason=_NOT_CARRIED[key]))
