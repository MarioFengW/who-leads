"""Pure rules for the run board: what state a run is in. No I/O here.

Everything a machine can tell us (live process, folder, "done" line, when
outcomes.jsonl last grew) wins over what an agent wrote in the ledger. The ledger
adds: a run that is planned (no folder yet), an evaluation with no run folder, and
a logged reason (a verdict or a stop) for a run that ended without a "done" line.
"""

from __future__ import annotations

import re

RUNNING = "running"
PLANNED = "planned"
FINISHED = "finished"
FAILED = "failed"
STOPPED = "stopped"
ENDED = "ended"  # folder, no done line, but a reason: a ledger verdict, or a DONE marker file
EVALUATION = "evaluation"  # no run folder, ledger has a verdict: an eval-only entry
ENDED_NO_REASON = "ended, no reason logged"
OVER = (FINISHED, FAILED, STOPPED, ENDED, EVALUATION, ENDED_NO_REASON)

STALE_MIN_S = 15 * 60  # never call a run stale before 15 minutes of silence
STALE_GAP_FACTOR = 5  # ... and only after 5x its usual gap between lines

_DONE = re.compile(r"\bdone(?: \(exit (-?\d+)\))?\s*$")


def parse_done(last_line: str | None) -> int | None:
    """Exit code from a cmd.log last line: '... done (exit N)' -> N, a bare '... done' -> 0,
    anything else -> None."""
    if not last_line:
        return None
    m = _DONE.search(last_line.strip())
    if not m:
        return None
    return int(m.group(1)) if m.group(1) is not None else 0


def derive_status(*, has_folder: bool, live: bool, done_exit: int | None,
                  ledger_stopped: bool, ledger_verdict: bool = False,
                  done_marker: bool = False) -> str:
    """One run's state from machine facts plus the ledger's stop and verdict entries.
    done_marker: the folder has a DONE file (its script returned; the exit status is not
    recorded, so it never counts as finished or failed, only as an explained end)."""
    if live:
        return RUNNING
    if not has_folder:
        if ledger_stopped:
            return STOPPED
        return EVALUATION if ledger_verdict else PLANNED
    if ledger_stopped:
        return STOPPED
    if done_exit is not None:
        return FINISHED if done_exit == 0 else FAILED
    return ENDED if (ledger_verdict or done_marker) else ENDED_NO_REASON


def shard_counts(shards: list[dict]) -> dict:
    """An eval split into shard folders (probe.shard_summary): how many shards there are, how many
    ended (a 'done' last line), how many of those failed, and the run's exit code: 0 when every
    shard finished with exit 0, the first non-zero exit once all shards ended, else None."""
    exits = [parse_done(s.get("last")) for s in shards]
    ended = [e for e in exits if e is not None]
    bad = [e for e in ended if e != 0]
    done_exit = None
    if shards and len(ended) == len(shards):
        done_exit = bad[0] if bad else 0
    return {"total": len(shards), "ended": len(ended), "failed": len(bad), "done_exit": done_exit}


def is_stale(*, status: str, silent_s: float | None, usual_gap_s: float | None) -> bool:
    """A running run whose outcomes.jsonl has not grown for much longer than usual."""
    if status != RUNNING or silent_s is None:
        return False
    limit = max(STALE_MIN_S, STALE_GAP_FACTOR * (usual_gap_s or 0))
    return silent_s > limit


# ---------------------------------------------------------------- grouping for the page
def task_of(run_id: str, ledger_task: str | None, tasks: list[dict]) -> str:
    """Which task a run belongs to. The ledger's optional `task` (key or label) wins;
    otherwise the longest matching id prefix from config.json; otherwise the default task."""
    if ledger_task:
        want = ledger_task.strip().lower()
        for t in tasks:
            if want in (t["key"].lower(), t["label"].lower()):
                return t["key"]
    best, best_len = None, -1
    for t in tasks:
        for p in t.get("prefixes", []):
            if run_id.startswith(p) and len(p) > best_len:
                best, best_len = t["key"], len(p)
    if best is not None:
        return best
    return next((t["key"] for t in tasks if t.get("default")), tasks[-1]["key"])


def renamed_from(folder_id: str, ledger_ids) -> str | None:
    """A folder renamed after the run ended ('A1mfast10.stopped-speedbar') belongs to the
    ledger entry 'A1mfast10'. Returns that ledger id, or None."""
    if "." not in folder_id:
        return None
    base = folder_id.split(".", 1)[0]
    return base if base in ledger_ids and base != folder_id else None


_KILLED_COPY = re.compile(r"^(.+)_killed\d{4}$")


def killed_copy_of(folder_id: str, ledger_ids) -> str | None:
    """A folder set aside when its run was killed and restarted under the same id
    ('A1u50lr6_s1_killed0755') is the stopped earlier attempt of the ledger entry
    'A1u50lr6_s1'. Returns that ledger id, or None."""
    m = _KILLED_COPY.match(folder_id)
    return m.group(1) if m and m.group(1) in ledger_ids else None


def is_reserved(run_id: str, pattern: str | None) -> bool:
    """A robot held back for a possible pre-registered test (config.json `reserved_runs`):
    the board shows that it trained, never any evaluation of it."""
    return bool(pattern) and re.search(pattern, run_id) is not None


def group_runs(runs: list[dict], tasks: list[dict], now: float, recent_h: float) -> list[dict]:
    """Runs by task (config order), then by state. Each group lists run ids:
    running (soonest end first), planned, recent (ended within recent_h, newest first) and
    older. An `archived` task puts every ended run in older (folded away on the page).
    A `hidden` task is left off the page entirely. Tasks with no runs are left out."""
    cut = now - recent_h * 3600
    out = []
    for t in tasks:
        if t.get("hidden"):
            continue
        mine = [r for r in runs if r.get("task") == t["key"]]
        if not mine:
            continue
        running = sorted((r for r in mine if r["status"] == RUNNING), key=lambda r: r.get("eta") or 9e12)
        planned = [r for r in mine if r["status"] == PLANNED]
        over = sorted((r for r in mine if r["status"] in OVER), key=lambda r: -(r.get("ended") or 0))
        recent = [] if t.get("archived") else [r for r in over if (r.get("ended") or now) >= cut]
        older = [r for r in over if r not in recent]
        out.append({"key": t["key"], "label": t["label"], "archived": bool(t.get("archived")),
                    **{k: [r["id"] for r in v] for k, v in
                       (("running", running), ("planned", planned), ("recent", recent), ("older", older))}})
    return out


def _span(sec: float) -> str:
    return f"{sec / 60:.0f} min" if sec < 5400 else f"{sec / 3600:.1f} h"


def needs_look(run: dict, now: float, recent_h: float) -> str | None:
    """A plain-words problem with one run, or None. Old problems (ended long ago) stay quiet."""
    if run.get("stale"):
        return f"no new output for {_span(run.get('silent_s') or 0)}"
    if run.get("warning"):
        return run["warning"]
    if (run.get("ended") or 0) < now - recent_h * 3600:
        return None
    if run["status"] == FAILED:
        return f"failed (exit {run.get('done_exit')})"
    if run["status"] == ENDED_NO_REASON:
        return "ended without a done line or a note"
    return None
