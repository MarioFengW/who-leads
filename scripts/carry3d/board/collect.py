"""who-leads run board collector: ask each machine what is actually there, merge with the
ledgers' notes, and write one self-contained HTML page plus board.json.

One rssh call per host per refresh (probe.py piped over stdin). Status comes from
the machines (status.py); the ledgers only add why/guess/bar/verdict/asks.

Settings: config.json (committed, nothing private) overlaid by config.local.json (gitignored:
the hosts' runs folder, the ssh wrapper, extra ledgers, Orca). $BOARD_CONFIG_LOCAL can point
at another local file. Template: config.example.json.

  uv run --no-sync python scripts/carry3d/board/collect.py          # one refresh
"""

from __future__ import annotations

import html
import json
import os
import re
import shlex
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(HERE))

import status as S
import study
from log import fold, read



LOCAL = Path(os.environ.get("BOARD_CONFIG_LOCAL") or HERE / "config.local.json")


def load_config() -> dict:
    cfg = json.loads((HERE / "config.json").read_text())
    if LOCAL.exists():
        cfg.update(json.loads(LOCAL.read_text()))
    return cfg


def require_local() -> None:
    """The private settings a real refresh needs (tests and imports work without them)."""
    if not LOCAL.exists():
        sys.exit(f"missing {LOCAL}: copy {HERE / 'config.example.json'} there and fill in the real values")
    for k in ("runs_dir", "rssh"):
        if not CFG.get(k):
            sys.exit(f"{LOCAL}: '{k}' is not set")


def ledger_path(p: str) -> Path:
    p = Path(os.path.expanduser(p))
    return p if p.is_absolute() else REPO / p


CFG = load_config()
OUT = Path(os.path.expanduser(CFG["out_dir"]))
RSSH = os.path.expanduser(CFG.get("rssh") or "rssh")
LEDGER = ledger_path(CFG["ledger"])  # this repo's ledger: notes, asks, agents, planned runs
# older ledgers (read-only): they only add notes to run folders that exist on the machines
NOTE_LEDGERS = [ledger_path(p) for p in CFG.get("note_ledgers", [])]
CMD_FIRST = re.compile(r"^(\d{4}-\d\d-\d\d_\d\d:\d\d:\d\d)\s+(?:rev\s+(\S+)\s+)?(\S+)\s*(.*)$")
STAMP = re.compile(r"^(\d{4}-\d\d-\d\d_\d\d:\d\d:\d\d)")
MODE_LABEL = {"both": "both told", "informed_minus": "only one told (-)",
              "informed_plus": "only one told (+)", "both_blind": "neither told"}


# ---------------------------------------------------------------- gathering
def probe_host(host: str) -> dict:
    """Exactly one rssh call. Returns the probe JSON or {'error': ...}."""
    t0 = time.time()
    try:
        p = subprocess.run([RSSH, host, f"BOARD_RUNS={shlex.quote(CFG['runs_dir'])} python3 -"],
                           input=(HERE / "probe.py").read_text(), capture_output=True, text=True,
                           timeout=CFG["probe_timeout_s"], check=False)
    except subprocess.TimeoutExpired:
        return {"error": f"no answer within {CFG['probe_timeout_s']} s"}
    except OSError as e:
        return {"error": str(e)}
    lines = [x for x in p.stdout.splitlines() if x.startswith("{") and "Only undergraduates" not in x]
    if not lines:
        err = " ".join(x for x in p.stderr.splitlines() if "Only undergraduates" not in x)
        return {"error": (err or f"no output (exit {p.returncode})")[-300:]}
    try:
        d = json.loads(lines[-1])
    except ValueError as e:
        return {"error": f"bad probe output: {e}"}
    d["probe_seconds"] = round(time.time() - t0, 1)
    return d


def orca_agents() -> dict:
    if not CFG.get("orca"):
        return {"error": "Orca not configured (config.local.json 'orca')"}
    try:
        p = subprocess.run([CFG["orca"], "agent", "list", "--json"], capture_output=True,
                           text=True, timeout=20, check=False)
        res = json.loads(p.stdout)["result"]["agents"]
    except Exception as e:  # noqa: BLE001 - fail soft: the board must not depend on Orca
        return {"error": f"Orca agent list not available ({type(e).__name__})"}
    rows = [{"agent": a.get("agent"), "state": a.get("state"), "title": a.get("title"),
             "updated": (a.get("updatedAt") or 0) / 1000}
            for a in res if a.get("workspace") in CFG.get("orca_workspaces", []) and a.get("kind") == "chat"]
    rows.sort(key=lambda r: (r["state"] != "working", -r["updated"]))
    return {"chats": rows}


# ---------------------------------------------------------------- deriving
def stamp_epoch(s: str | None) -> float | None:
    m = STAMP.match(s or "")
    if not m:
        return None
    return datetime.strptime(m.group(1), "%Y-%m-%d_%H:%M:%S").timestamp()


def iso_epoch(s: str | None) -> float | None:
    try:
        return datetime.fromisoformat(s).timestamp() if s else None
    except ValueError:
        return None


def parse_cmd(first: str | None) -> dict:
    m = CMD_FIRST.match(first or "")
    if not m:
        return {}
    args = m.group(4).split()
    budget = None
    for i, a in enumerate(args[:-1]):
        if a in ("--robot-steps", "--timesteps"):
            try:
                budget = int(args[i + 1])
            except ValueError:
                pass
    return {"started": stamp_epoch(m.group(1)), "rev": m.group(2), "script": m.group(3),
            "args": m.group(4), "budget": budget}


def build_run(host: str, folder: dict | None, live: dict | None, note: dict | None,
              now: float, probe_time: float | None) -> dict:
    folder = folder or {}
    note = note or {}
    oc = folder.get("outcomes") or {}
    done = S.parse_done(folder.get("cmd_last"))
    last_stamp = stamp_epoch(folder.get("cmd_last"))
    shards = None
    if folder.get("shards"):  # an eval split into shard folders, each with its own run.log
        shards = S.shard_counts(folder["shards"])
        shards["live"] = len((live or {}).get("shards") or [])
        done = shards.pop("done_exit")
        stamps = [stamp_epoch(x.get("last")) for x in folder["shards"]]
        last_stamp = max((t for t in stamps if t), default=None)
    status = S.derive_status(has_folder=bool(folder), live=bool(live), done_exit=done,
                             ledger_stopped=bool(note.get("stopped")),
                             ledger_verdict=bool(note.get("verdict")),
                             done_marker=bool(folder.get("done_marker")))
    # ages are measured by the remote clock at probe time; shift to "now"
    shift = (now - probe_time) if probe_time else 0
    silent = oc.get("silent_s")
    silent = silent + shift if silent is not None else None
    run = {"id": folder.get("id") or note.get("id"), "host": host, "status": status,
           "stale": S.is_stale(status=status, silent_s=silent, usual_gap_s=oc.get("usual_gap_s")),
           "silent_s": silent, "usual_gap_s": oc.get("usual_gap_s"), "done_exit": done,
           "live": live, "note": note, **parse_cmd(folder.get("cmd_first"))}
    last = oc.get("last") or {}
    run["kind"] = "eval" if status == S.EVALUATION or shards or note.get("run_kind") == "eval" else "train"
    if shards:
        run["shards"] = shards
        starts = [t for t in (stamp_epoch(x.get("first")) for x in folder["shards"]) if t]
        run["started"] = min(starts) if starts else None
    run["steps"] = last.get("robot_steps")
    known = run["steps"] is not None  # other trainers' outcomes files: no step count, no curve
    run["rate"] = oc.get("recent_rate") if known else None
    run["per_million"] = (oc.get("per_million") or []) if known else []
    run["by_cat"] = (oc.get("by_cat") or []) if known else []
    modes = {m: v for m, v in ((folder.get("eval") or {}).get("modes") or {}).items() if m != "?"}
    run["eval"] = modes or None
    run["auto_bar"] = folder.get("bar")
    if S.is_reserved(str(run["id"]), CFG.get("reserved_runs")):
        # training-health only: evaluation reads of reserved robots stay on the machines
        run["eval"], run["auto_bar"], run["reserved"] = None, None, CFG.get("reserved_text") or "reserved"
    run["checkpoints"] = folder.get("checkpoints")
    run["has_outcomes"] = folder.get("has_outcomes", False)
    if folder.get("done_marker"):  # kept apart from done_exit: the exit status is unknown
        run["done_marker"] = True
    if status == S.RUNNING and run["rate"] and run.get("budget") and run["steps"] is not None:
        left = max(0, run["budget"] - run["steps"])
        run["eta"] = now + left / run["rate"]
    # when did it end (for grouping)
    if status in S.OVER and not folder:  # ledger-only: the time of the verdict or stop
        run["ended"] = iso_epoch(note.get("verdict_ts") if status == S.EVALUATION else note.get("last_ts"))
    if status in S.OVER and folder:
        ended = last_stamp if done is not None else None
        if ended is None and silent is not None:
            ended = now - silent
        if ended is None and folder.get("dir_age_s") is not None:
            ended = now - folder["dir_age_s"] - shift
        run["ended"] = ended
    if note.get("stopped") and live:
        run["warning"] = "ledger says stopped, but the process is still alive"
    if note.get("host") and folder and note["host"] != host:
        run["warning"] = f"ledger says host {note['host']}; folder found on {host}"
    return run


def pick_host(cands: dict, ledger_host: str | None) -> str:
    """Which host's folder represents a run id that exists on several hosts.
    cands: host -> (folder, live). A placeholder folder never beats a real one; then prefer
    a live process, an outcomes file, the most recently changed folder, the ledger's host."""
    def key(item):
        h, (f, live) = item
        f = f or {}
        text = f"{f.get('cmd_first') or ''} {f.get('cmd_last') or ''}"
        return ("placeholder" not in text, bool(live), bool(f.get("has_outcomes")),
                -(f.get("dir_age_s") if f.get("dir_age_s") is not None else float("inf")),
                h == ledger_host)
    return max(cands.items(), key=key)[0]


def load_notes() -> tuple[dict, dict]:
    """This repo's folded ledger, and the run notes of every ledger merged (this repo's wins)."""
    led = fold(read(LEDGER))
    notes: dict[str, dict] = {}
    for path in NOTE_LEDGERS:  # their `task` keys belong to another board's config: dropped
        notes.update({rid: {k: v for k, v in n.items() if k != "task"}
                      for rid, n in fold(read(path))["runs"].items()})
    for rid, n in led["runs"].items():
        notes[rid] = {**notes.get(rid, {}), **n}
    return led, notes


def merge_split(rid: str, parts: dict) -> tuple[str, dict, dict | None]:
    """One eval whose shard folders sit on several hosts (same id): one run, host 'ws7+ws8'."""
    folder = {"id": rid, "shards": [], "dir_age_s": None}
    live: dict = {}
    for f, lv in parts.values():
        folder["shards"] += f.get("shards") or []
        if f.get("dir_age_s") is not None:
            folder["dir_age_s"] = min(folder["dir_age_s"] or f["dir_age_s"], f["dir_age_s"])
        if lv:
            live.setdefault("etime", lv.get("etime"))
            live.setdefault("pids", []).extend(lv.get("pids") or [])
            live.setdefault("shards", []).extend(lv.get("shards") or [])
    return "+".join(parts), folder, (live or None)


def collect() -> dict:
    now = time.time()
    prev = {}
    try:
        prev = json.loads((OUT / "board.json").read_text())
    except (OSError, ValueError):
        pass
    led, notes = load_notes()
    with ThreadPoolExecutor(len(CFG["hosts"]) + 1) as ex:
        futs = {h: ex.submit(probe_host, h) for h in CFG["hosts"]}
        orca_f = ex.submit(orca_agents)
        probes = {h: f.result() for h, f in futs.items()}
        orca = orca_f.result()

    def shown(i: str, f: dict, live: dict) -> bool:
        return bool(f.get("has_outcomes") or f.get("shards") or i in notes or i in live)

    cands = {}  # run id -> {host: (folder, live)} over reachable hosts
    for h in CFG["hosts"]:
        p = probes[h]
        if "error" in p:
            continue
        live = p.get("live") or {}
        folders = {f["id"]: f for f in p.get("runs", [])}
        for i, f in folders.items():
            if shown(i, f, live):
                cands.setdefault(i, {})[h] = (f, live.get(i))
        for i in live:
            if i not in folders:
                cands.setdefault(i, {})[h] = ({"id": i}, live[i])
    # an eval split into shard folders under the same id on several hosts is one run
    split = {i: c for i, c in cands.items() if len(c) > 1 and all(f.get("shards") for f, _ in c.values())}
    owner = {i: pick_host(c, (notes.get(i) or {}).get("host")) for i, c in cands.items()
             if len(c) > 1 and i not in split}

    hosts, runs, seen = {}, [], set()
    for h in CFG["hosts"]:
        p = probes[h]
        old_host = (prev.get("hosts") or {}).get(h, {})
        if "error" in p:
            hosts[h] = {**{k: v for k, v in old_host.items() if k not in ("error", "reachable")},
                        "reachable": False, "error": p["error"],
                        "unreachable_since": old_host.get("unreachable_since") or now}
            for r in prev.get("runs", []):
                if r.get("host") == h and r["id"] not in seen and r["id"] not in cands:
                    seen.add(r["id"])
                    r = dict(r, old_data=True, note=note_for(r["id"], notes, seen) or r.get("note") or {})
                    runs.append(r)
            continue
        hosts[h] = {"reachable": True, "cores": p.get("cores"), "load": p.get("load"),
                    "mem_mb": p.get("mem_mb"), "tmux": p.get("tmux"), "checked": now,
                    "probe_seconds": p.get("probe_seconds"), "lab_error": p.get("lab_error")}
        live = p.get("live") or {}
        folders = {f["id"]: f for f in p.get("runs", [])}
        ids = [i for i, f in folders.items() if shown(i, f, live)]
        ids += [i for i in live if i not in folders]
        for rid in ids:
            if rid in seen or rid in split or owner.get(rid, h) != h:
                continue
            seen.add(rid)
            runs.append(build_run(h, folders.get(rid) or ({"id": rid} if rid in live else None),
                                  live.get(rid), note_for(rid, notes, seen), now, p.get("probe_time")))
    for rid, parts in split.items():
        host, folder, live = merge_split(rid, parts)
        seen.add(rid)
        pt = min(probes[h].get("probe_time") or now for h in parts)
        runs.append(build_run(host, folder, live, note_for(rid, notes, seen), now, pt))
    for rid in led["runs"]:  # ledger-only (this repo's ledger): planned, or stopped before start
        if rid not in seen:
            note = notes[rid]
            r = build_run(note.get("host") or "?", None, None, note, now, None)
            if note.get("host") in hosts and not hosts[note["host"]]["reachable"]:
                r["old_data"] = True
            runs.append(r)
    tasks = CFG["tasks"]
    for r in runs:
        r["task"] = S.task_of(r["id"], (r.get("note") or {}).get("task"), tasks)
    hidden = {t["key"] for t in tasks if t.get("hidden")}
    attention = [{"id": r["id"], "text": t} for r in runs if r["task"] not in hidden
                 if (t := S.needs_look(r, now, CFG["earlier_after_h"]))]
    attention += [{"id": None, "text": f"{h} unreachable; its runs show the last known data"}
                  for h, d in hosts.items() if not d.get("reachable")]
    return {"generated": now, "hosts": hosts, "runs": runs, "asks": list(led["asks"].values()),
            "agents": list(led["agents"].values()), "orca": orca,
            "groups": S.group_runs(runs, tasks, now, CFG["earlier_after_h"]), "attention": attention}


def note_for(rid: str, notes: dict, seen: set) -> dict | None:
    """The ledger note for a folder. A renamed folder ('X.stopped-...') also takes X's note
    underneath its own, and X then no longer shows as a separate planned run."""
    base = S.renamed_from(rid, notes)
    if base is None:
        killed = S.killed_copy_of(rid, notes) if rid not in notes else None
        if killed is None:
            return notes.get(rid)
        # the earlier attempt of a run that was killed and restarted under the same id: it keeps
        # the entry's description and stop reason, never the restarted run's verdict
        b = notes[killed]
        keep = {k: b[k] for k in ("host", "title", "change", "task", "run_kind") if k in b}
        return {**keep, "id": rid, "stopped": True, "reason": b.get("stop_reason") or b.get("reason")}
    seen.add(base)
    return {**notes[base], **notes.get(rid, {}), "id": rid}


# ---------------------------------------------------------------- page
def esc(x) -> str:
    return html.escape("" if x is None else str(x))


def clock(t: float | None, now: float) -> str:
    if not t:
        return "-"
    d = datetime.fromtimestamp(t)
    same = d.date() == datetime.fromtimestamp(now).date()
    return d.strftime("%H:%M") if same else d.strftime("%b %d %H:%M")


def ago(sec: float | None) -> str:
    if sec is None:
        return "-"
    sec = max(0, sec)
    if sec < 90:
        return f"{sec:.0f} s"
    if sec < 5400:
        return f"{sec / 60:.0f} min"
    if sec < 172800:
        return f"{sec / 3600:.1f} h"
    return f"{sec / 86400:.1f} days"


def spark(pm: list) -> str:
    """Tiny chart: success share (line) and crash share (red) per million steps."""
    pts = [(m, ep, ok, cr) for m, ep, ok, cr, *_ in pm if ep]
    if not pts:
        return '<span class="muted">no episodes yet</span>'
    w, h, step = max(40, 9 * len(pts)), 30, 9
    ok_line = " ".join(f"{4 + i * step},{h - 2 - (h - 4) * ok / ep:.1f}" for i, (_, ep, ok, _) in enumerate(pts))
    cr_line = " ".join(f"{4 + i * step},{h - 2 - (h - 4) * cr / ep:.1f}" for i, (_, ep, _, cr) in enumerate(pts))
    tip = "\n".join(f"{m}-{m + 1}M: success {100 * ok / ep:.0f}%, crash {100 * cr / ep:.0f}% ({ep} episodes)"
                    for m, ep, ok, cr in pts)
    # headline: the newest million, unless it has only just started (few episodes)
    m, ep, ok, cr = pts[-1] if len(pts) < 2 or 3 * pts[-1][1] >= pts[-2][1] else pts[-2]
    return (f'<span class="spark" title="{esc(tip)}"><svg width="{w}" height="{h}" viewBox="0 0 {w} {h}">'
            f'<line x1="0" y1="{h - 2}" x2="{w}" y2="{h - 2}" class="axis"/>'
            f'<line x1="0" y1="{2 + (h - 4) * 0.2:.1f}" x2="{w}" y2="{2 + (h - 4) * 0.2:.1f}" class="grid"/>'
            f'<polyline points="{ok_line}" class="ok"/><polyline points="{cr_line}" class="cr"/></svg></span>'
            f'<span class="nums">{m}-{m + 1}M: <b>{100 * ok / ep:.0f}%</b> success, '
            f'<span class="crash">{100 * cr / ep:.0f}%</span> crash</span>')


STATUS_CLASS = {S.RUNNING: "s-run", S.PLANNED: "s-plan", S.FINISHED: "s-ok", S.FAILED: "s-bad",
                S.STOPPED: "s-stop", S.ENDED_NO_REASON: "s-warn", S.ENDED: "s-stop",
                S.EVALUATION: "s-ok"}


def eval_cell(v) -> str:
    """One mode's eval: [ok25, trials] or [ok25, trials, success] (probe.eval_summary).
    ok25 counts runs that end within 25 cm (timeouts included); success = real finishes."""
    ok, n = v[0], v[1]
    cell = f"<b>{ok}</b>/{n}"
    if len(v) > 2 and v[2] is not None:
        cell += f' <span class="small">(finished {v[2]})</span>'
    return cell


def run_rows(r: dict, now: float) -> str:
    n = r.get("note") or {}
    budget, steps = r.get("budget"), r.get("steps")
    if budget and steps is not None:
        frac = min(1.0, steps / budget)
        prog = (f'<div class="bar"><div style="width:{100 * frac:.1f}%"></div></div>'
                f'<span class="small">{steps / 1e6:.2f}M / {budget / 1e6:g}M steps</span>')
    elif steps is not None:
        prog = f'<span class="small">{steps / 1e6:.2f}M steps</span>'
    elif r.get("shards"):
        sc = r["shards"]
        prog = (f'<div class="bar"><div style="width:{100 * sc["ended"] / max(1, sc["total"]):.1f}%"></div></div>'
                f'<span class="small">{sc["ended"]} / {sc["total"]} shards done'
                + (f', {sc["live"]} running' if sc.get("live") else "")
                + (f', <span class="crash">{sc["failed"]} failed</span>' if sc.get("failed") else "") + '</span>')
    else:
        prog = '<span class="muted">-</span>'
    speed = f"{r['rate'] * 3600 / 1e6:.2f}M/h" if r.get("rate") and r["status"] == S.RUNNING else "-"
    eta = clock(r.get("eta"), now) if r.get("eta") else "-"
    st = f'<span class="pill {STATUS_CLASS.get(r["status"], "")}">{esc(r["status"])}</span>'
    if r["status"] in (S.FINISHED, S.FAILED) and r.get("done_exit") not in (None, 0):
        st += f' <span class="small">exit {r["done_exit"]}</span>'
    if r.get("stale"):
        st += (f' <span class="pill s-bad" title="outcomes.jsonl has not grown for '
               f'{ago(r.get("silent_s"))}; usual gap {ago(r.get("usual_gap_s"))}">STALE</span>')
    if r.get("old_data"):
        st += ' <span class="small">(host unreachable: last known)</span>'
    if r.get("verdict") or n.get("verdict"):
        v = n.get("verdict")
        st += f' <span class="pill v-{esc(v)}">verdict: {esc(v)}</span>'
    live = r.get("live") or {}
    if live:
        st += f'<div class="small muted">pid {esc(live.get("main_pid") or live.get("pids"))}, up {esc(live.get("etime"))}</div>'
    if r["status"] == S.RUNNING and r.get("silent_s") is not None:
        st += f'<div class="small muted">last line {ago(r["silent_s"])} ago</div>'
    if r.get("ended"):
        st += f'<div class="small muted">ended {clock(r["ended"], now)}</div>'
    ev = r.get("eval")
    evs = ("<br>".join(f'{esc(MODE_LABEL.get(m, m))}: {eval_cell(v)}' for m, v in ev.items())
           if ev else ('<span class="muted">not yet</span>' if r["status"] == S.RUNNING
                       else '<span class="muted">no eval.json</span>' if r.get("has_outcomes") else "-"))
    ab = r.get("auto_bar")
    if isinstance(ab, dict) and "pass" in ab:
        evs += f'<div class="small">auto bar check: <b>{"pass" if ab["pass"] else "fail"}</b></div>'
    title = n.get("title") or ""
    notes = []
    for key, label in (("change", "Change"), ("guess", "Guess"), ("bar", "Keep/kill bar"),
                       ("note", "Verdict note"), ("reason", "Stop reason")):
        if n.get(key):
            notes.append(f'<span class="lbl">{label}:</span> {esc(n[key])}')
    if r.get("done_marker") and r.get("done_exit") is None:
        notes.append('<span class="small muted">DONE marker file; exit status not recorded</span>')
    if r.get("reserved"):
        notes.append(f'<span class="small muted">{esc(r["reserved"])}</span>')
    if r.get("warning"):
        notes.append(f'<span class="warn">{esc(r["warning"])}</span>')
    if not n:
        notes.append('<span class="muted">no notes logged</span>')
    elif n.get("last_by"):
        notes.append(f'<span class="muted">notes by {esc(n["last_by"])}</span>')
    started = clock(r.get("started"), now)
    meta = f'started {started}' + (f' · rev {esc(r["rev"])}' if r.get("rev") else "")
    if r.get("checkpoints"):
        meta += f' · {r["checkpoints"]} checkpoints'
    cls = ' class="old"' if r.get("old_data") else ""
    return (f'<tbody{cls}><tr><td class="rid"><b>{esc(r["id"])}</b><div class="small">{esc(title)}</div></td>'
            f'<td>{esc(r.get("host"))}</td><td>{st}</td><td>{prog}</td><td>{speed}</td><td>{eta}</td>'
            f'<td>{spark(r.get("per_million") or [])}</td><td class="small">{evs}</td></tr>'
            f'<tr class="sub"><td colspan="8">{" · ".join(notes)}<span class="meta">{meta}'
            f'{" · " + esc(r.get("args")) if r.get("args") else ""}</span></td></tr></tbody>')


def table(runs: list, now: float) -> str:
    head = ("<thead><tr><th>Run</th><th>Host</th><th>Status</th><th>Progress</th><th>Speed</th>"
            "<th>Done at ~</th><th>Training: success / crash per 1M steps</th><th>Final check "
            "(ends within 25 cm)</th></tr></thead>")
    return f'<table>{head}{"".join(run_rows(r, now) for r in runs)}</table>'


CSS = """
:root{--bg:#fbfbfa;--fg:#1d1d1f;--muted:#6b6b70;--line:#e2e2e0;--card:#fff;--acc:#2f6fb3;
--ok:#2e7d4f;--bad:#c0392b;--warn:#a86b00;--barbg:#e9e9e6}
@media (prefers-color-scheme:dark){:root{--bg:#17181a;--fg:#e6e6e3;--muted:#9a9aa0;--line:#2e3034;
--card:#1e2023;--acc:#6ea8e6;--ok:#5cc28a;--bad:#ef6f61;--warn:#e0a640;--barbg:#33363a}}
body{background:var(--bg);color:var(--fg);font:13px/1.4 system-ui,-apple-system,"Segoe UI",sans-serif;margin:16px 20px}
h1{font-size:18px;margin:0 0 4px}h2{font-size:14px;margin:18px 0 6px;border-bottom:1px solid var(--line);padding-bottom:3px}
.muted{color:var(--muted)}.small{font-size:11.5px}.warn{color:var(--warn)}.crash{color:var(--bad)}
.alarm{background:var(--bad);color:#fff;padding:10px 14px;font-size:16px;font-weight:600;border-radius:6px;margin:8px 0}
table{border-collapse:collapse;width:100%;background:var(--card)}
th{text-align:left;font-weight:600;font-size:11.5px;color:var(--muted);border-bottom:1px solid var(--line);padding:4px 6px}
td{padding:5px 6px;vertical-align:top}tbody{border-bottom:1px solid var(--line)}
tr.sub td{padding-top:0;font-size:11.5px;color:var(--fg)}
.meta{display:block;color:var(--muted);font-size:11px;word-break:break-all}
.lbl{color:var(--muted)}.rid{min-width:120px;max-width:220px}
.pill{display:inline-block;padding:0 6px;border-radius:9px;font-size:11.5px;border:1px solid var(--line)}
.s-run{color:var(--acc);border-color:var(--acc)}.s-ok{color:var(--ok);border-color:var(--ok)}
.s-bad{color:var(--bad);border-color:var(--bad)}.s-warn{color:var(--warn);border-color:var(--warn)}
.s-stop,.s-plan{color:var(--muted)}.v-pass{color:var(--ok)}.v-fail,.v-killed{color:var(--bad)}
.bar{width:120px;height:7px;background:var(--barbg);border-radius:4px;overflow:hidden;margin:3px 0}
.bar div{height:100%;background:var(--acc)}
.spark svg{vertical-align:middle;margin-right:6px}.spark .ok{fill:none;stroke:var(--ok);stroke-width:1.6}
.spark .cr{fill:none;stroke:var(--bad);stroke-width:1.2}.spark .axis{stroke:var(--line)}
.spark .grid{stroke:var(--line);stroke-dasharray:2 2}.nums{font-size:11.5px}
tbody.old{opacity:.5}.hosts div{margin:1px 0}.down{color:var(--bad);font-weight:600}
details summary{cursor:pointer;color:var(--muted);margin:14px 0 6px}
ul{margin:4px 0;padding-left:18px}
"""


def page(b: dict) -> str:
    now = b["generated"]
    hosts = []
    for h, d in b["hosts"].items():
        if d.get("reachable"):
            mem = d.get("mem_mb") or {}
            load = d.get("load") or [0]
            hosts.append(
                f'<div><b>{esc(h)}</b>: reachable · {d.get("cores")} cores · load {load[0]:.0f} '
                f'({100 * load[0] / max(1, d.get("cores") or 1):.0f}% busy) · '
                f'{(mem.get("MemAvailable") or 0) / 1024:.0f} of {(mem.get("MemTotal") or 0) / 1024:.0f} GB free · '
                f'tmux: {esc(" ".join(d.get("tmux") or []) or "none")}'
                + (f' <span class="warn">({esc(d["lab_error"])})</span>' if d.get("lab_error") else "")
                + "</div>")
        else:
            hosts.append(f'<div class="muted"><b>{esc(h)}</b>: <span class="down">unreachable</span> since '
                         f'{clock(d.get("unreachable_since"), now)} ({esc(d.get("error"))}); '
                         f'showing last known data, greyed</div>')
    asks = [a for a in b["asks"] if a.get("open")]
    ask_html = ("<ul>" + "".join(f'<li><b>#{a["n"]}</b> {esc(a["text"])} <span class="muted small">'
                                 f'({esc(a.get("by"))}, {esc((a.get("ts") or "")[5:16].replace("T", " "))})</span></li>'
                                 for a in asks) + "</ul>") if asks else '<p class="muted">Nothing waiting.</p>'
    look = b.get("attention") or []
    look_html = ('<div class="small warn">Needs a look: ' + "; ".join(
        f'{esc(a["id"]) + ": " if a.get("id") else ""}{esc(a["text"])}' for a in look) + "</div>") if look else ""
    by_id = {r["id"]: r for r in b["runs"]}
    body = []
    for g in b["groups"]:
        live = [by_id[i] for i in g["running"] + g["planned"] + g["recent"]]
        counts = " · ".join(f"{len(g[k])} {w}" for k, w in (("running", "running"), ("planned", "planned"),
                                                            ("recent", "ended today"), ("older", "older"))
                            if g[k])
        body.append(f'<h2>{esc(g["label"])} <span class="muted">({counts})</span></h2>')
        if live:
            body.append(table(live, now))
        if g["older"]:
            body.append(f'<details><summary>{len(g["older"])} ended runs</summary>'
                        f'{table([by_id[i] for i in g["older"]], now)}</details>')
    ag = "".join(f'<li><b>{esc(a["name"])}</b>: {esc(a["doing"])} <span class="muted small">'
                 f'({esc((a.get("ts") or "")[5:16].replace("T", " "))})</span></li>' for a in b["agents"])
    orca = b.get("orca") or {}
    if "error" in orca:
        oc = f'<li class="muted">{esc(orca["error"])}</li>'
    else:
        oc = "".join(f'<li><span class="pill {"s-run" if c["state"] == "working" else "s-plan"}">'
                     f'{esc(c["state"])}</span> {esc(c["agent"])}: {esc(c["title"])} '
                     f'<span class="muted small">(updated {clock(c["updated"], now)})</span></li>'
                     for c in orca.get("chats", []))
    gen = datetime.fromtimestamp(now).strftime("%Y-%m-%d %H:%M:%S")
    limit = CFG["stale_page_after_min"]
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta http-equiv="refresh" content="60">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>who-leads run board</title>
<style>{CSS}</style></head><body>
<h1>who-leads run board</h1>
<div>Last refreshed <b>{gen}</b> <span class="muted" id="age"></span>. Status is read from the machines every 3 min;
notes (why, guess, bar, verdict) come from <code>{esc(CFG["ledger"])}</code> (plus older ledgers, notes only).</div>
<div id="alarm" class="alarm" style="display:none"></div>
<div class="hosts small">{"".join(hosts)}</div>
<h2>Waiting on you <span class="muted">({len(asks)})</span></h2>{ask_html}{look_html}
{"".join(body)}
<h2>Agents</h2><ul>{ag or '<li class="muted">No agent lines in the ledger.</li>'}</ul>
<div class="small muted">Orca chats in workspaces "{esc(", ".join(CFG.get("orca_workspaces", [])))}":</div><ul class="small">{oc or '<li class="muted">none</li>'}</ul>
<p class="small muted">"Steps" are robot steps (each of the two robots counts). Crash = collision, bar detached, or bar dropped.
STALE = still running but its log has not grown for at least 15 min and 5x its usual gap.
"Ended, no reason logged" = no live process, no "done" line, no stop note.</p>
<script>
(function(){{var gen={now * 1000:.0f},lim={limit}*60000;
function tick(){{var a=Date.now()-gen,m=Math.round(a/60000);
document.getElementById('age').textContent='('+(m<1?'just now':m+' min ago')+')';
var el=document.getElementById('alarm');
if(a>lim){{el.style.display='block';el.textContent='WARNING: this data is '+m+' minutes old. The refresh loop may have stopped (see scripts/carry3d/board/README.md).';}}
else el.style.display='none';}}
tick();setInterval(tick,15000);}})();
</script></body></html>
"""


def write_atomic(path: Path, text: str) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text)
    os.replace(tmp, path)


def main() -> None:
    require_local()
    OUT.mkdir(parents=True, exist_ok=True)
    b = collect()
    try:
        write_atomic(OUT / "study.html", study.page(b["runs"], study.load_studies(), time.time()))
    except Exception as e:  # the study page must never stop the board
        print(f"study page failed: {type(e).__name__}: {e}")
    for r in b["runs"]:
        r.pop("by_cat", None)  # only the study page uses it; keep board.json small
    write_atomic(OUT / "board.json", json.dumps(b, indent=1, ensure_ascii=False))
    write_atomic(OUT / "index.html", page(b))
    up = sum(1 for h in b["hosts"].values() if h.get("reachable"))
    counts = {}
    for r in b["runs"]:
        counts[r["status"]] = counts.get(r["status"], 0) + 1
    print(f"{datetime.now():%H:%M:%S} hosts up {up}/{len(b['hosts'])} runs {counts} -> {OUT / 'index.html'}")


if __name__ == "__main__":
    main()
