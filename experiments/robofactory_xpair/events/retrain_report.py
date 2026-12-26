"""Compare completed 10-scene screens. Run locally with --meow2 for teacher-1 rows."""
import argparse
import os
import shlex
import json
import inspect
from pathlib import Path
import subprocess
import sys

CONDITIONS = ("normal", "short", "late", "slow")
REMOTE = os.environ.get("RPL_ADAPTER_DIR", "RPL/adapter_retrain")


def collect(root, names, summary):
    rows = {}
    for name in names:
        modes = "base-soft" if name == "fix01" else "soft"
        for cond in CONDITIONS:
            folder = root / name / f"{cond}_1000-1009_{modes}"
            if not (folder / "run.txt").exists():
                continue
            header = (folder / "run.txt").read_text().splitlines()[0]
            if not header.startswith(f"modes={modes.replace('-', ' ')} seeds=1000..1009 cap=40 "):
                raise ValueError(header)
            results = {}
            for mode in modes.split("-"):
                paths = [folder / mode / f"{s}.txt" for s in range(1000, 1010)]
                if all(p.exists() and p.stat().st_size for p in paths):
                    key = "vanilla" if mode == "base" else name
                    results[key] = [int(p.read_text()) for p in paths]
            if len(results) != len(modes.split("-")):
                continue
            subprocess.run([sys.executable, str(summary), str(folder)],
                           stdout=subprocess.DEVNULL, check=True)
            for key, values in results.items():
                rows.setdefault(key, {})[cond] = values
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--meow2", action="store_true")
    parser.add_argument("--known-hosts", type=Path)
    args = parser.parse_args()
    rows = collect(Path.home() / "rf_logs/event-adapter-retrain/closed",
                   ["fix01", "plain_t0.5", "plain_t0", "old"], Path(__file__).with_name("summarize.py"))
    if args.meow2:
        ssh = ["ssh", "-oBatchMode=yes", "-oStrictHostKeyChecking=yes"]
        if args.known_hosts:
            ssh.append(f"-oUserKnownHostsFile={args.known_hosts}")
        script = "import json, sys, subprocess\nfrom pathlib import Path\n"
        script += f"CONDITIONS = {CONDITIONS!r}\n" + inspect.getsource(collect)
        script += 'print(json.dumps(collect(Path("closed"), ["center_t1", "plain_t1"], "events/summarize.py")))'
        rows.update(json.loads(subprocess.check_output(
            ssh + ["meow2", f"cd {shlex.quote(REMOTE)} && python3 -"], input=script, text=True)))
    print("Scenes 1000–1009, cap 40. Parentheses show paired wins/losses vs PC vanilla.")
    print("| Policy | Normal | Short | Late | Slow |")
    print("|---|---|---|---|---|")
    for name, row in rows.items():
        cells = []
        for cond in CONDITIONS:
            if cond not in row:
                cells.append("—")
                continue
            cell = f"{sum(row[cond])}/10"
            base = rows.get("vanilla", {}).get(cond)
            if base and name != "vanilla":
                delta = [x-y for x, y in zip(row[cond], base)]
                cell += f" (+{delta.count(1)}/−{delta.count(-1)})"
            cells.append(cell)
        print("| " + " | ".join([name] + cells) + " |")


if __name__ == "__main__":
    main()
