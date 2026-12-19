"""Add a note to the who-leads run ledger (docs/carry3d/runs/ledger.jsonl). Append-only.

The board reads run status from the machines; the ledger only holds what a
machine cannot know: why a run exists, the guess, the keep/kill bar, the verdict,
open questions for the user, and what each agent is doing.

  uv run python scripts/carry3d/board/log.py --by opus run --id A1any10 --host meow3 \
      --title "..." --change "..." --guess "expect X; if Y it means Z" --bar "..." [--task onepost]
  uv run python scripts/carry3d/board/log.py --by opus verdict --id A1any10 --verdict pass --note "..."
  uv run python scripts/carry3d/board/log.py --by opus stop --id A1any10 --reason "..."
  uv run python scripts/carry3d/board/log.py --by opus ask --text "decision waiting on the user"
  uv run python scripts/carry3d/board/log.py --by opus resolve --ask 3 --note "user said ..."
  uv run python scripts/carry3d/board/log.py --by opus agent --name opus --doing "watching A1 runs"
  uv run python scripts/carry3d/board/log.py show            # folded view: last entry wins per field
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

# Only this repo's ledger is ever written; older ledgers the board reads (config.local.json
# note_ledgers) stay untouched.
LEDGER = Path(__file__).resolve().parents[3] / "docs" / "carry3d" / "runs" / "ledger.jsonl"
try:
    TASKS = [t["key"] for t in json.loads((Path(__file__).with_name("config.json")).read_text())["tasks"]]
except (OSError, ValueError, KeyError):
    TASKS = []


def read(path: Path = LEDGER) -> list[dict]:
    if not path.exists():
        return []
    out = []
    for line in path.read_text().splitlines():
        line = line.strip()
        if line:
            try:
                out.append(json.loads(line))
            except ValueError:
                pass
    return out


def fold(entries: list[dict]) -> dict:
    """Last entry wins per run id and field. Returns runs, asks, agents."""
    runs: dict[str, dict] = {}
    asks: dict[int, dict] = {}
    agents: dict[str, dict] = {}
    for e in entries:
        kind = e.get("kind")
        # agent ledgers also write "launch" (= run), "result" (= verdict) and "note" rows
        kind = {"launch": "run", "result": "verdict"}.get(kind, kind)
        if kind == "note" and e.get("id") not in runs:  # a note alone never makes a run
            continue
        if kind == "note":  # ... and never replaces the run's title
            e = {"kind": "note", "id": e["id"], "ts": e.get("ts"), "by": e.get("by"),
                 "last_note": e.get("title") or e.get("note")}
        if kind in ("run", "verdict", "stop", "restart", "note") and e.get("id"):
            r = runs.setdefault(e["id"], {"id": e["id"]})
            for k, v in e.items():
                if k in ("kind", "ts", "by", "id") or v in (None, ""):
                    continue
                r[k] = v
            r.setdefault("first_ts", e.get("ts"))
            r["last_ts"], r["last_by"] = e.get("ts"), e.get("by")
            if kind == "stop":
                r["stopped"] = True
                r["stop_reason"] = e.get("reason")
            if kind == "restart":  # same id started again: the earlier stop no longer describes it
                r.pop("stopped", None)
                r["restarted_ts"] = e.get("ts")
            if kind == "verdict":
                r["verdict_ts"] = e.get("ts")
        elif kind == "ask" and e.get("n") is not None:
            asks[int(e["n"])] = {"n": int(e["n"]), "text": e.get("text", ""), "ts": e.get("ts"),
                                 "by": e.get("by"), "open": True}
        elif kind == "resolve" and e.get("ask") is not None:
            a = asks.setdefault(int(e["ask"]), {"n": int(e["ask"]), "text": "?"})
            a.update(open=False, resolved_note=e.get("note", ""), resolved_ts=e.get("ts"))
        elif kind == "agent" and e.get("name"):
            agents[e["name"]] = {"name": e["name"], "doing": e.get("doing", ""),
                                 "ts": e.get("ts"), "by": e.get("by")}
    return {"runs": runs, "asks": asks, "agents": agents}


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--by", help="who is writing this entry (agent name, or 'backfill')")
    p.add_argument("--ledger", type=Path, default=LEDGER)
    sub = p.add_subparsers(dest="kind", required=True)
    r = sub.add_parser("run", help="describe a run (planned or already started)")
    r.add_argument("--id", required=True)
    r.add_argument("--host")
    r.add_argument("--title", help="plain words: what the robots do in this run")
    r.add_argument("--change", help="the single change versus the run it is compared with")
    r.add_argument("--guess", help="expect X; if Y instead, it means Z")
    r.add_argument("--bar", help="keep/kill bar")
    r.add_argument("--task", choices=TASKS or None,
                   help="optional; without it the board guesses the task from the id prefix (config.json)")
    r.add_argument("--status", choices=["planned"], help="only 'planned'; the machines decide the rest")
    r.add_argument("--kind", dest="run_kind", choices=["train", "eval"],
                   help="eval = an evaluation with no run folder of its own")
    v = sub.add_parser("verdict")
    v.add_argument("--id", required=True)
    v.add_argument("--verdict", required=True, choices=["pass", "fail", "killed", "inconclusive"])
    v.add_argument("--note")
    s = sub.add_parser("stop", help="say why a run was stopped")
    s.add_argument("--id", required=True)
    s.add_argument("--reason", required=True)
    rst = sub.add_parser("restart", help="a stopped run was started again under the same id")
    rst.add_argument("--id", required=True)
    rst.add_argument("--note", dest="restart_note")
    a = sub.add_parser("ask", help="a decision waiting on the user")
    a.add_argument("--text", required=True)
    rs = sub.add_parser("resolve")
    rs.add_argument("--ask", type=int, required=True)
    rs.add_argument("--note")
    ag = sub.add_parser("agent")
    ag.add_argument("--name", required=True)
    ag.add_argument("--doing", required=True)
    sub.add_parser("show", help="print the folded ledger")
    args = p.parse_args(argv)

    if args.kind == "show":
        print(json.dumps(fold(read(args.ledger)), indent=1, ensure_ascii=False))
        return
    if not args.by:
        p.error("--by <agent name> is required (put it before the subcommand)")
    entry = {"ts": datetime.now().astimezone().isoformat(timespec="seconds"), "by": args.by,
             "kind": args.kind}
    for k, val in vars(args).items():
        if k not in ("by", "kind", "ledger") and val not in (None, ""):
            entry[k] = val
    if args.kind == "ask":
        entry["n"] = 1 + max((int(e["n"]) for e in read(args.ledger)
                              if e.get("kind") == "ask" and e.get("n") is not None), default=0)
    args.ledger.parent.mkdir(parents=True, exist_ok=True)
    with args.ledger.open("a") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    print(f"logged {args.kind}" + (f" #{entry['n']}" if "n" in entry else "") + f" -> {args.ledger}",
          file=sys.stderr)


if __name__ == "__main__":
    main()
