import sys
from pathlib import Path

# ported from co-carry-lab tests/test_board_status.py; the shard and probe tests at the end are new
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "carry3d" / "board"))

from status import (
    ENDED,
    ENDED_NO_REASON,
    EVALUATION,
    FAILED,
    FINISHED,
    PLANNED,
    RUNNING,
    STOPPED,
    derive_status,
    group_runs,
    is_reserved,
    is_stale,
    killed_copy_of,
    needs_look,
    parse_done,
    renamed_from,
    shard_counts,
    task_of,
)


def st(**kw):
    base = {"has_folder": True, "live": False, "done_exit": None, "ledger_stopped": False}
    base.update(kw)
    return derive_status(**base)


def test_parse_done():
    assert parse_done("2026-12-15_19:43:40 done (exit 0)") == 0
    assert parse_done("2026-12-15_19:43:40 done (exit 137)") == 137
    assert parse_done("2026-12-15_18:55:46 rev 7d5703c sb3_pair --seed 0") is None
    assert parse_done("") is None and parse_done(None) is None
    assert parse_done("2026-12-15_01:04:27 done") == 0  # bare done line = finished
    assert parse_done("2026-12-15_01:04:27 done; see notes") is None


def test_live_process_wins_over_everything():
    assert st(live=True) == RUNNING
    assert st(live=True, ledger_stopped=True, done_exit=0) == RUNNING


def test_planned_only_in_ledger():
    assert st(has_folder=False) == PLANNED
    assert st(has_folder=False, ledger_stopped=True) == STOPPED


def test_folderless_with_verdict_is_an_evaluation():
    assert st(has_folder=False, ledger_verdict=True) == EVALUATION
    assert st(has_folder=False, ledger_verdict=True, ledger_stopped=True) == STOPPED


def test_done_line_exit_code():
    assert st(done_exit=0) == FINISHED
    assert st(done_exit=1) == FAILED


def test_ledger_stop_and_unexplained_end():
    assert st(ledger_stopped=True) == STOPPED
    assert st(ledger_stopped=True, done_exit=143) == STOPPED
    assert st() == ENDED_NO_REASON


def test_verdict_is_a_logged_reason():
    assert st(ledger_verdict=True) == ENDED
    assert st(ledger_verdict=True, done_exit=0) == FINISHED
    assert st(ledger_verdict=True, live=True) == RUNNING


def test_stale_needs_15_min_and_5x_usual_gap():
    assert not is_stale(status=RUNNING, silent_s=10 * 60, usual_gap_s=5)
    assert is_stale(status=RUNNING, silent_s=16 * 60, usual_gap_s=5)
    # slow run (memory): usual gap 5 min -> needs 25 min of silence
    assert not is_stale(status=RUNNING, silent_s=20 * 60, usual_gap_s=300)
    assert is_stale(status=RUNNING, silent_s=26 * 60, usual_gap_s=300)
    assert not is_stale(status=FINISHED, silent_s=10**6, usual_gap_s=5)
    assert not is_stale(status=RUNNING, silent_s=None, usual_gap_s=None)


TASKS = [
    {"key": "onepost", "label": "One-Post Floor", "prefixes": ["OP"]},
    {"key": "openfloor", "label": "Open Floor", "prefixes": ["A0", "A1"]},
    {"key": "earlier", "label": "Earlier work", "prefixes": ["P2"], "default": True, "archived": True},
]


def test_task_from_ledger_then_prefix_then_default():
    assert task_of("OP_plain_s0", None, TASKS) == "onepost"
    assert task_of("A1mfast10.stopped-speedbar", None, TASKS) == "openfloor"
    assert task_of("P2rand", None, TASKS) == "earlier"
    assert task_of("weird", None, TASKS) == "earlier"  # no prefix -> default task
    assert task_of("A1any10", "onepost", TASKS) == "onepost"  # the ledger field wins
    assert task_of("A1any10", "One-Post Floor", TASKS) == "onepost"  # label works too
    assert task_of("A1any10", "typo", TASKS) == "openfloor"  # unknown value -> prefix


def test_longest_prefix_wins():
    tasks = TASKS + [{"key": "x", "label": "X", "prefixes": ["A1m"]}]
    assert task_of("A1many10", None, tasks) == "x"
    assert task_of("A1any10", None, tasks) == "openfloor"


def test_renamed_folder_points_at_its_ledger_entry():
    assert renamed_from("A1mfast10.stopped-speedbar", {"A1mfast10"}) == "A1mfast10"
    assert renamed_from("A1mfast10.stopped-speedbar", set()) is None
    assert renamed_from("A1mfast10", {"A1mfast10"}) is None


def r(i, status, task, **kw):
    return {"id": i, "status": status, "task": task, **kw}


def test_group_by_task_then_state():
    now = 100_000.0
    runs = [
        r("A1b", RUNNING, "openfloor", eta=now + 600), r("A1a", RUNNING, "openfloor", eta=now + 60),
        r("A1p", PLANNED, "openfloor"), r("A0new", FINISHED, "openfloor", ended=now - 3600),
        r("A0old", FINISHED, "openfloor", ended=now - 30 * 3600), r("A0newer", STOPPED, "openfloor", ended=now - 60),
        r("P2x", FINISHED, "earlier", ended=now - 60), r("P2run", RUNNING, "earlier"),
    ]
    g = group_runs(runs, TASKS, now, recent_h=24)
    assert [x["key"] for x in g] == ["openfloor", "earlier"]  # config order; empty one-post left out
    of = g[0]
    assert of["running"] == ["A1a", "A1b"]  # soonest end first
    assert of["planned"] == ["A1p"]
    assert of["recent"] == ["A0newer", "A0new"]  # newest first
    assert of["older"] == ["A0old"]
    ea = g[1]
    assert ea["archived"] and ea["running"] == ["P2run"]
    assert ea["recent"] == [] and ea["older"] == ["P2x"]  # archived: every ended run folds away


def test_needs_look_only_for_live_or_recent_problems():
    now = 100_000.0
    assert needs_look(r("a", RUNNING, "t", stale=True, silent_s=1800), now, 24) == "no new output for 30 min"
    assert needs_look(r("a", RUNNING, "t"), now, 24) is None
    assert needs_look(r("a", FAILED, "t", ended=now - 60, done_exit=1), now, 24) == "failed (exit 1)"
    assert needs_look(r("a", FAILED, "t", ended=now - 48 * 3600, done_exit=1), now, 24) is None
    assert needs_look(r("a", ENDED_NO_REASON, "t", ended=now - 60), now, 24)
    assert needs_look(r("a", FINISHED, "t", ended=now - 60), now, 24) is None


# ---- collector: offline cache vs live duplicate; eval summaries ----
import json as _json

import collect as C
import probe as P


def test_live_run_on_reachable_host_beats_cached_copy_from_unreachable_host(tmp_path, monkeypatch):
    prev = {"hosts": {}, "runs": [{"id": "runX", "host": "ws6", "status": FINISHED, "has_outcomes": True},
                                  {"id": "runOnly6", "host": "ws6", "status": FINISHED}]}
    (tmp_path / "board.json").write_text(_json.dumps(prev))
    (tmp_path / "ledger.jsonl").write_text("")
    probes = {
        "ws6": {"error": "down"},
        "ws7": {"cores": 4, "load": 1, "runs": [{"id": "runX", "has_outcomes": False}],
                "live": {"runX": {"main_pid": 1, "pids": [1], "etime": "01:00"}}},
    }
    monkeypatch.setattr(C, "OUT", tmp_path)
    monkeypatch.setattr(C, "LEDGER", tmp_path / "ledger.jsonl")
    monkeypatch.setattr(C, "NOTE_LEDGERS", [])
    monkeypatch.setitem(C.CFG, "hosts", ["ws6", "ws7"])
    monkeypatch.setattr(C, "probe_host", lambda h: probes[h])
    monkeypatch.setattr(C, "orca_agents", lambda: [])
    runs = {r["id"]: r for r in C.collect()["runs"]}
    assert runs["runX"]["host"] == "ws7" and runs["runX"]["status"] == RUNNING
    assert not runs["runX"].get("old_data")
    assert runs["runOnly6"]["host"] == "ws6" and runs["runOnly6"]["old_data"]
    assert len([1 for r in C.collect()["runs"] if r["id"] == "runX"]) == 1


def _eval(tmp_path, obj):
    p = tmp_path / "eval.json"
    p.write_text(_json.dumps(obj))
    return P.eval_summary(str(p))


def test_eval_summary_list_schema_and_skips_non_dicts(tmp_path):
    s = _eval(tmp_path, [{"mode": "both", "ok25": 3, "trials": 4, "success": 2}, "junk", 7, None,
                         {"mode": "both", "ok25": 1, "trials": 4, "success": 1}])
    assert s["modes"] == {"both": [4, 8, 3]}


def test_eval_summary_dict_rows_per_trial(tmp_path):
    rows = [{"mode": "both", "ok25": True, "outcome": "success"},
            {"mode": "both", "ok25": True, "outcome": "timeout"},
            {"mode": "both", "ok25": False, "outcome": "collision"},
            {"mode": "both_blind", "ok25": False, "outcome": "success"}, "junk"]
    s = _eval(tmp_path, {"models": {}, "rows": rows})
    assert s["modes"] == {"both": [2, 3, 1], "both_blind": [0, 1, 1]}


def test_eval_summary_legacy_rows_have_unknown_success(tmp_path):
    s = _eval(tmp_path, [{"mode": "both", "ok25": 3, "trials": 4}])
    assert s["modes"]["both"] == [3, 4, None]


def test_eval_cell_hides_finished_when_unknown():
    assert "finished" not in C.eval_cell([3, 4, None])
    assert "finished" not in C.eval_cell([3, 4])
    assert "finished 2" in C.eval_cell([3, 4, 2])


def test_eval_summary_zero_success_cells_and_stranger_dicts(tmp_path):
    import json

    from probe import eval_summary

    p = tmp_path / "eval.json"
    # sb3_pair cell with 0 finishes: Counter dropped the "success" key
    p.write_text(json.dumps([{"mode": "both", "ok25": 5, "trials": 16, "timeout": 16},
                             {"mode": "old", "ok25": 3, "trials": 16}]))
    assert eval_summary(str(p))["modes"] == {"both": [5, 16, 0], "old": [3, 16, None]}
    # sb3_stranger_eval: dict wrapper around aggregated cells
    p.write_text(json.dumps({"A": "x", "B": "y", "rows": [
        {"mode": "both", "ok25": 12, "trials": 16, "success": 11, "detach": 4},
        {"mode": "both", "ok25": 10, "trials": 16, "timeout": 6}]}))
    assert eval_summary(str(p))["modes"] == {"both": [22, 32, 11]}


def test_killed_copy_points_at_its_ledger_entry():
    assert killed_copy_of("A1u50lr6_s1_killed0755", {"A1u50lr6_s1"}) == "A1u50lr6_s1"
    assert killed_copy_of("A1u50lr6_s1_killed0755", set()) is None
    assert killed_copy_of("A1u50lr6_s1", {"A1u50lr6_s1"}) is None
    assert killed_copy_of("A1u50lr6_s1_killed", {"A1u50lr6_s1"}) is None


def test_restart_entry_clears_the_stop_and_keeps_its_reason():
    import log as L

    e = [{"kind": "run", "id": "X", "host": "ws3", "title": "t", "ts": "1"},
         {"kind": "stop", "id": "X", "reason": "killed by the system", "ts": "2"}]
    assert L.fold(e)["runs"]["X"]["stopped"] is True
    f = L.fold(e + [{"kind": "restart", "id": "X", "restart_note": "same args", "ts": "3"}])["runs"]["X"]
    assert "stopped" not in f and f["stop_reason"] == "killed by the system" and f["restarted_ts"] == "3"
    # a later stop of the restarted run counts again
    g = L.fold(e + [{"kind": "restart", "id": "X", "ts": "3"}, {"kind": "stop", "id": "X", "reason": "bar", "ts": "4"}])
    assert g["runs"]["X"]["stopped"] is True and g["runs"]["X"]["stop_reason"] == "bar"
    # a host correction logged after a stop does not un-stop the run
    h = L.fold(e + [{"kind": "run", "id": "X", "host": "ws4", "ts": "5"}])["runs"]["X"]
    assert h["stopped"] is True and h["host"] == "ws4"


def _collect_with(tmp_path, monkeypatch, ledger, probes):
    (tmp_path / "ledger.jsonl").write_text("".join(_json.dumps(x) + "\n" for x in ledger))
    monkeypatch.setattr(C, "OUT", tmp_path)
    monkeypatch.setattr(C, "LEDGER", tmp_path / "ledger.jsonl")
    monkeypatch.setattr(C, "NOTE_LEDGERS", [])
    monkeypatch.setitem(C.CFG, "hosts", list(probes))
    monkeypatch.setattr(C, "probe_host", lambda h: probes[h])
    monkeypatch.setattr(C, "orca_agents", lambda: [])
    out = C.collect()
    return {r["id"]: r for r in out["runs"]}, out


def test_restarted_run_finishes_and_its_killed_copy_is_stopped(tmp_path, monkeypatch):
    ledger = [{"kind": "run", "id": "R1", "host": "ws3", "title": "t", "ts": "2026-12-16T07:20:00+08:00"},
              {"kind": "stop", "id": "R1", "reason": "killed by the system", "ts": "2026-12-16T07:59:00+08:00"},
              {"kind": "restart", "id": "R1", "restart_note": "from scratch", "ts": "2026-12-16T08:00:00+08:00"},
              {"kind": "verdict", "id": "R1", "verdict": "pass", "note": "n", "ts": "2026-12-16T09:00:00+08:00"}]
    done = "2026-12-16_09:00:00 done (exit 0)"
    probes = {"ws3": {"cores": 4, "load": 1, "live": {}, "runs": [
        {"id": "R1", "has_outcomes": True, "cmd_last": done, "outcomes": {}},
        {"id": "R1_killed0755", "has_outcomes": True, "outcomes": {}, "dir_age_s": 10.0}]}}
    runs, out = _collect_with(tmp_path, monkeypatch, ledger, probes)
    assert runs["R1"]["status"] == FINISHED and not runs["R1"].get("warning")
    k = runs["R1_killed0755"]
    assert k["status"] == STOPPED and k["note"]["reason"] == "killed by the system"
    assert "verdict" not in k["note"] and k["note"]["title"] == "t"
    assert not [a for a in out["attention"] if a["id"] in ("R1", "R1_killed0755")]
    # without the restart entry the old behaviour stands: the ledger stop wins
    runs2, _ = _collect_with(tmp_path, monkeypatch, ledger[:2], probes)
    assert runs2["R1"]["status"] == STOPPED


def test_done_marker_is_an_explained_end_with_unknown_exit_status(tmp_path, monkeypatch):
    assert st(done_marker=True) == ENDED
    assert st(done_marker=True, done_exit=1) == FAILED and st(done_marker=True, done_exit=0) == FINISHED
    assert st(done_marker=True, ledger_stopped=True) == STOPPED and st(done_marker=True, live=True) == RUNNING
    ledger = [{"kind": "run", "id": i, "host": "ws4", "run_kind": "eval", "ts": "2026-12-16T09:12:00+08:00"}
              for i in ("E1", "E2")]
    probes = {"ws4": {"cores": 4, "load": 1, "live": {}, "runs": [
        {"id": "E1", "has_outcomes": False, "done_marker": True, "dir_age_s": 5.0},
        {"id": "E2", "has_outcomes": False, "dir_age_s": 5.0}]}}
    runs, out = _collect_with(tmp_path, monkeypatch, ledger, probes)
    e1 = runs["E1"]
    assert e1["status"] == ENDED and e1["done_exit"] is None and e1["done_marker"] is True
    assert "exit status not recorded" in C.run_rows(e1, 0.0)
    assert runs["E2"]["status"] == ENDED_NO_REASON and "done_marker" not in runs["E2"]
    assert [a["id"] for a in out["attention"]] == ["E2"]


# who-leads has no reserved runs (config.json has no reserved_runs); the mechanism stays, tested
# with an inline pattern instead of co-carry-lab's Open Floor seed list.
RESERVED = r"^A1lr6_s(?:[4-9]|1[01])(?:$|[._])"
RESERVED_TEXT = "reserved, unscored until the user decides"


def test_reserved_pattern():
    for rid in ("A1lr6_s4", "A1lr6_s11", "A1lr6_s8.old"):
        assert is_reserved(rid, RESERVED), rid
    for rid in ("A1lr6_s3", "A1lr6_s12", "PF_base_s21"):
        assert not is_reserved(rid, RESERVED), rid
    assert not is_reserved("A1lr6_s4", None)
    assert not C.CFG.get("reserved_runs")


def test_reserved_robot_shows_training_but_no_evaluation(tmp_path, monkeypatch):
    monkeypatch.setitem(C.CFG, "reserved_runs", RESERVED)
    monkeypatch.setitem(C.CFG, "reserved_text", RESERVED_TEXT)
    ev = {"modes": {"both": [256, 256, 250]}}
    oc = {"last": {"robot_steps": 6000000}, "per_million": [[0, 10, 5, 1, 4]]}
    probes = {"ws8": {"cores": 4, "load": 1, "live": {}, "runs": [
        {"id": "A1lr6_s8", "has_outcomes": True, "cmd_last": "2026-12-16_09:00:00 done (exit 0)",
         "outcomes": oc, "eval": ev, "bar": {"pass": True}},
        {"id": "A1lr6_s3", "has_outcomes": True, "cmd_last": "2026-12-16_09:00:00 done (exit 0)",
         "outcomes": oc, "eval": ev, "bar": {"pass": True}}]}}
    runs, _ = _collect_with(tmp_path, monkeypatch, [], probes)
    held, free = runs["A1lr6_s8"], runs["A1lr6_s3"]
    assert held["eval"] is None and held["auto_bar"] is None and held["reserved"]
    assert held["status"] == FINISHED and held["steps"] == 6000000 and held["per_million"]
    assert free["eval"] == {"both": [256, 256, 250]} and free["auto_bar"] == {"pass": True} and "reserved" not in free
    html_held, html_free = C.run_rows(held, 0.0), C.run_rows(free, 0.0)
    assert RESERVED_TEXT in html_held and "256/256" not in html_held and "auto bar" not in html_held
    assert RESERVED_TEXT not in html_free and "auto bar" in html_free


# ---------------------------------------------------------------- who-leads: eval shards, probe matching
def test_shard_counts_running_finished_failed():
    run = [{"first": "2026-12-17_16:48:01 start a", "last": "2026-12-17_17:01:00 done (exit 0)"},
           {"first": "2026-12-17_16:48:01 start b", "last": "blocked 12/64"}]
    assert shard_counts(run) == {"total": 2, "ended": 1, "failed": 0, "done_exit": None}
    ok = [{"last": "x done (exit 0)"}, {"last": "y done (exit 0)"}]
    assert shard_counts(ok)["done_exit"] == 0
    bad = [{"last": "x done (exit 0)"}, {"last": "y done (exit 3)"}]
    assert shard_counts(bad) == {"total": 2, "ended": 2, "failed": 1, "done_exit": 3}
    assert shard_counts([])["done_exit"] is None


def test_finished_shard_eval_is_finished_not_ended_without_reason():
    c = shard_counts([{"last": "x done (exit 0)"}])
    assert st(done_exit=c["done_exit"]) == FINISHED


def test_probe_run_dir_of_output_dir_and_eval_positional():
    from probe import run_dir_of

    R = "/r/runs/who-leads"
    train = f"/v/bin/python scripts/carry3d/sb3_pair.py --output-dir {R}/PF_base_s21 --task postfloor".split()
    assert run_dir_of(train) == f"{R}/PF_base_s21"
    assert run_dir_of(f"python x.py --output-dir={R}/A --seed 1".split()) == f"{R}/A"
    shard = (f"/v/bin/python scripts/carry3d/onepost_cross_eval.py {R}/EVpool1/L12_self "
             f"POOLsym_s12={R}/POOLsym_s12:10000000 --eval-key 1").split()
    assert run_dir_of(shard) == f"{R}/EVpool1/L12_self"  # never the model spec's run folder
    assert run_dir_of(f"python x.py --seed 1 {R}/B".split()) is None
    assert run_dir_of("tmux new-session -d -s PF bash run_remote.sh PF 0-9".split()) is None


def test_eval_split_over_two_hosts_is_one_run_with_older_ledger_notes(tmp_path, monkeypatch):
    old = tmp_path / "old.jsonl"
    old.write_text("".join(_json.dumps(x) + "\n" for x in [
        {"ts": "2026-12-17T16:45:05+08:00", "by": "o", "kind": "run", "id": "EVpool1", "host": "ws7+ws8",
         "title": "final stranger test", "task": "onepost"},
        {"ts": "2026-12-17T16:45:05+08:00", "by": "o", "kind": "run", "id": "OldOnly", "title": "elsewhere"}]))
    sh7 = [{"name": "L11_self", "first": "2026-12-17_16:48:01 start", "last": "2026-12-17_17:00:00 done (exit 0)"},
           {"name": "L11_x", "first": "2026-12-17_16:48:01 start", "last": "blocked 10/64"}]
    sh8 = [{"name": "L12_self", "first": "2026-12-17_16:49:00 start", "last": "2026-12-17_17:05:00 done (exit 0)"}]
    probes = {"ws7": {"cores": 4, "load": 1, "runs": [{"id": "EVpool1", "has_outcomes": False, "shards": sh7}],
                      "live": {"EVpool1": {"pids": [5], "etime": "05:00", "shards": ["L11_x"]}}},
              "ws8": {"cores": 4, "load": 1, "live": {}, "runs": [{"id": "EVpool1", "has_outcomes": False,
                                                                   "shards": sh8}]}}
    runs, _ = _collect_with(tmp_path, monkeypatch, [], probes)
    monkeypatch.setattr(C, "NOTE_LEDGERS", [old])
    runs = {r["id"]: r for r in C.collect()["runs"]}
    ev = runs["EVpool1"]
    assert ev["host"] == "ws7+ws8" and ev["status"] == RUNNING and ev["kind"] == "eval"
    assert ev["shards"] == {"total": 3, "ended": 2, "failed": 0, "live": 1}
    assert ev["note"]["title"] == "final stranger test" and ev["task"] == "eval"
    assert "OldOnly" not in runs  # an older ledger never adds runs of its own
    probes["ws7"]["live"] = {}
    sh7[1]["last"] = "2026-12-17_17:10:00 done (exit 0)"
    ev = {r["id"]: r for r in C.collect()["runs"]}["EVpool1"]
    assert ev["status"] == FINISHED and ev["shards"]["ended"] == 3
    assert ev["ended"] == C.stamp_epoch("2026-12-17_17:10:00") and ev["started"] == C.stamp_epoch("2026-12-17_16:48:01")
