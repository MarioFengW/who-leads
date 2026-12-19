"""Remote probe for the who-leads run board. Stdlib only, read-only, prints ONE JSON document.

Run by collect.py as:  rssh <host> 'BOARD_RUNS=<runs dir> python3 -' < probe.py
BOARD_RUNS is the folder holding one sub-folder per run (runs/who-leads on the lab hosts); it comes
from the board's private config (config.local.json), never from this file.
It only lists folders and reads small text files; no writes, no du, no walks.
"""
import itertools
import json
import os
import re
import subprocess
import time

LAB = os.environ.get("BOARD_RUNS", "").rstrip("/")
NOW = time.time()
SMALL = 256 * 1024  # never read more than this from one text file


def sh(args, timeout=10):
    try:
        return subprocess.run(args, capture_output=True, text=True, timeout=timeout, check=False).stdout
    except Exception:  # noqa: BLE001 - probe must never crash
        return ""


def head_tail(path):
    """First and last non-empty line of a small text file."""
    try:
        size = os.path.getsize(path)
        with open(path, "rb") as f:
            head = f.read(4096)
            if size > 8192:
                f.seek(size - 4096)
            tail = f.read() if size > 4096 else head
    except OSError:
        return None, None
    h = [x for x in head.decode("utf-8", "replace").splitlines() if x.strip()]
    t = [x for x in tail.decode("utf-8", "replace").splitlines() if x.strip()]
    return (h[0] if h else None), (t[-1] if t else None)


def outcomes(path):
    try:
        st = os.stat(path)
        if st.st_size > 16 * SMALL:
            return {"error": "outcomes.jsonl too big to read"}
        rows = []
        with open(path) as f:
            for line in f:
                try:
                    rows.append(json.loads(line))
                except ValueError:
                    pass
    except OSError as e:
        return {"error": str(e)}
    out = {"lines": len(rows), "silent_s": round(NOW - st.st_mtime, 1)}
    if not rows:
        return out
    bins = {}
    cats = {}  # per million: partner category -> [episodes, successes] (study.py categories)
    for r in rows:
        k = int(r.get("robot_steps", 0) // 1_000_000)
        c = cats.setdefault(k, {})
        for key, ns in (r.get("by_kind") or {}).items():
            cat = (key.split("@s:", 1)[1].removesuffix("~m") if "@s:" in key else
                   "pool" if "@" in key else "self~m" if key.endswith("~m") else "self")
            v = c.setdefault(cat, [0, 0])
            v[0] += ns[0]
            v[1] += ns[1]
        b = bins.setdefault(k, [0, 0, 0, 0])
        b[0] += r.get("episodes", 0)
        b[1] += r.get("success", 0)
        b[2] += r.get("collision", 0) + r.get("detach", 0) + r.get("drop", 0)
        b[3] += r.get("timeout", 0)
    out["per_million"] = [[k] + bins[k] for k in sorted(bins)]  # [M, episodes, success, crash, timeout]
    if any(cats.values()):
        out["by_cat"] = [[k, cats[k]] for k in sorted(cats)]
    last = rows[-1]
    out["last"] = last
    el = [r.get("elapsed_s", 0) for r in rows[-31:]]
    gaps = sorted(b - a for a, b in itertools.pairwise(el) if b >= a)
    out["usual_gap_s"] = gaps[len(gaps) // 2] if gaps else None
    k = rows[-11] if len(rows) > 10 else rows[0]
    dt = last.get("elapsed_s", 0) - k.get("elapsed_s", 0)
    ds = last.get("robot_steps", 0) - k.get("robot_steps", 0)
    if dt > 0 and ds > 0:
        out["recent_rate"] = ds / dt
    elif last.get("elapsed_s"):
        out["recent_rate"] = last.get("robot_steps", 0) / last["elapsed_s"]
    return out


_OUTCOMES = ("success", "collision", "timeout", "detach", "drop")


def eval_summary(path):
    try:
        if os.path.getsize(path) > SMALL:
            return {"error": "eval.json too big"}
        with open(path) as f:
            rows = json.load(f)
    except (OSError, ValueError) as e:
        return {"error": str(e)}
    # modes: {mode: [ok25, trials, success]}. ok25 also counts timeouts that end within 25 cm;
    # success counts only real finishes (e.g. the One-Post 2 s hold), so both are kept apart.
    # Rows come as a list, or in a dict under "rows" (sb3_stranger_eval, onepost_eval, sb3_anydir_eval).
    # Each row is either an aggregated cell (has "trials": mode, ok25, trials, outcome counts) or one
    # trial (no "trials": mode, ok25, outcome or success). sb3_pair writes outcome counts from a Counter,
    # so a cell with 0 finishes has no "success" key: if any outcome key is present, missing success = 0.
    # success stays None only for a mode whose rows carry no outcome information at all.
    items = rows.get("rows", []) if isinstance(rows, dict) else rows
    items = [r for r in items if isinstance(r, dict)] if isinstance(items, list) else []
    modes = {}
    for r in items:
        m = modes.setdefault(r.get("mode", "?"), [0, 0, None])
        if "trials" in r:  # aggregated cell
            m[0] += r.get("ok25", 0) or 0
            m[1] += r.get("trials", 0) or 0
            known = any(k in r for k in _OUTCOMES)
            succ = (r.get("success", 0) or 0) if known else None
        else:  # one trial
            m[0] += 1 if r.get("ok25") else 0
            m[1] += 1
            if "success" in r:
                succ = 1 if r["success"] else 0
            elif "outcome" in r:
                succ = 1 if r["outcome"] == "success" else 0
            else:
                succ = None
        if succ is not None:
            m[2] = (m[2] or 0) + succ
    return {"modes": modes, "rows": len(items)}


def small_json(path):
    try:
        if os.path.getsize(path) > 16384:
            return {"error": "too big"}
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError) as e:
        return {"error": str(e)}


def run_dir_of(toks):
    """The run folder a process writes to: the value of --output-dir, else the first positional
    argument after the .py script (onepost_cross_eval.py OUT ...). Model specs (NAME=PATH) that
    point into other run folders are never taken."""
    for i, t in enumerate(toks[:-1]):
        if t == "--output-dir":
            return toks[i + 1]
        if t.startswith("--output-dir="):
            return t.split("=", 1)[1]
    for i, t in enumerate(toks[:-1]):
        if t.endswith(".py"):
            nxt = toks[i + 1]
            return nxt if not nxt.startswith("-") and "=" not in nxt else None
    return None


def live_runs():
    """Run id -> live processes. A process belongs to run X when it writes to LAB/X or to a
    shard folder LAB/X/<shard> (eval shards); shard names are listed."""
    live = {}
    if not LAB:
        return live
    rows = []
    for line in sh(["ps", "-u", os.environ.get("USER", ""), "-ww", "-o", "pid=,ppid=,etime=,args="]).splitlines():
        parts = line.split(None, 3)
        if len(parts) == 4:
            rows.append(parts)
    for pid, ppid, etime, args in rows:
        if "python" not in args:  # skip tmux, bash and nice wrappers: only the python processes count
            continue
        out = run_dir_of(args.split())
        if not out or not out.startswith(LAB + "/"):
            continue
        rel = out[len(LAB) + 1:].strip("/").split("/")
        if not rel or not rel[0]:
            continue
        rec = live.setdefault(rel[0], {"pids": [], "etime": etime})
        rec["pids"].append(int(pid))
        if len(rel) > 1:
            rec.setdefault("shards", [])
            if rel[1] not in rec["shards"]:
                rec["shards"].append(rel[1])
        if "uv run" not in args and int(ppid) not in rec["pids"] and "main_pid" not in rec:
            rec["main_pid"], rec["etime"] = int(pid), etime  # the oldest real python, not a fork
    for rec in live.values():
        if "shards" in rec:  # several shard processes: no single main process
            rec.pop("main_pid", None)
            rec["shards"].sort()
    return live


def shard_summary(d, names):
    """An eval folder made of shard sub-folders, each with its own run.log ('<time> start ...'
    first, '<time> done (exit N)' last). Returns None when the folder has no shards."""
    shards = []
    for n in sorted(names):
        sd = os.path.join(d, n)
        if not os.path.isdir(sd):
            continue
        log = os.path.join(sd, "run.log")
        if not os.path.exists(log):
            continue
        first, last = head_tail(log)
        shards.append({"name": n, "first": first, "last": last})
    if not shards:
        return None
    hosts_done = []
    for n in names:
        if n.startswith("host_") and n.endswith(".log"):
            _, last = head_tail(os.path.join(d, n))
            hosts_done.append(bool(last and "done" in last))
    return {"shards": shards, "host_logs_done": hosts_done}


def meminfo():
    info = {}
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                k, v = line.split(":", 1)
                if k in ("MemTotal", "MemAvailable"):
                    info[k] = int(v.split()[0]) // 1024
    except OSError:
        pass
    return info


def main():
    out = {"probe_time": NOW, "lab": LAB, "cores": os.cpu_count(), "load": list(os.getloadavg()),
           "mem_mb": meminfo(), "live": live_runs(),
           "tmux": [s for s in sh(["tmux", "ls", "-F", "#{session_name}"], 5).split() if s],
           "runs": []}
    try:
        if not LAB:
            raise OSError("BOARD_RUNS not set (see config.local.json)")
        names = os.listdir(LAB)
    except OSError as e:
        out["lab_error"] = str(e)
        names = []
    for n in sorted(names):
        d = os.path.join(LAB, n)
        if not os.path.isdir(d):
            continue
        files = set(os.listdir(d))
        run = {"id": n, "has_outcomes": "outcomes.jsonl" in files,
               "dir_age_s": round(NOW - os.path.getmtime(d), 1)}
        if "cmd.log" in files:
            run["cmd_first"], run["cmd_last"] = head_tail(os.path.join(d, "cmd.log"))
        if "DONE" in files:  # marker file some eval scripts touch when their last command returns
            run["done_marker"] = True
        if not run["has_outcomes"] and "cmd.log" not in files:
            sh_sum = shard_summary(d, files)
            if sh_sum:
                run.update(sh_sum)
        if run["has_outcomes"]:
            run["outcomes"] = outcomes(os.path.join(d, "outcomes.jsonl"))
            if "eval.json" in files:
                run["eval"] = eval_summary(os.path.join(d, "eval.json"))
            if "bar.json" in files:
                run["bar"] = small_json(os.path.join(d, "bar.json"))
            if "checkpoints" in files:
                try:
                    run["checkpoints"] = len([f for f in os.listdir(os.path.join(d, "checkpoints"))
                                              if re.match(r"model_\d+_steps\.zip$", f)])
                except OSError:
                    pass
        out["runs"].append(run)
    print(json.dumps(out))


if __name__ == "__main__":
    main()
