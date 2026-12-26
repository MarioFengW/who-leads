"""Compare soft-control rollout logs with the old runs, using the same decision budget."""
import argparse
import json
from pathlib import Path


def summarize_episode(folder, seed, cap):
    trace = folder / f"{seed}.log"
    with trace.open() as stream:
        rows = [json.loads(line[6:]) for line in stream if line.startswith("EVENT ")]
    success = int(trace.with_suffix(".txt").read_text())
    if not rows or success not in (0, 1) or (not success and len(rows) < cap):
        raise ValueError(f"Missing or truncated observations in {trace}")
    if any(r['step'] != i or r['arm'] != 0 for i, r in enumerate(rows)):
        raise ValueError("Requires one guided arm (arm 0) with uninterrupted decisions")
    predicted_now = any(r['prob'].index(max(r['prob'])) == 1 for r in rows[:cap])
    return int(success and len(rows) <= cap), int(predicted_now)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("old", type=Path, help="original condition directory containing base and soft")
    p.add_argument("new", type=Path, help="refit condition directory containing soft")
    args = p.parse_args()
    def config(path):
        header, setup = (path / "run.txt").read_text().splitlines()[:2]
        first, last = header.split(" seeds=")[1].split()[0].split("..")
        return int(first), int(last), int(header.split(" cap=")[1].split()[0]), setup
    start, end, cap, setup = config(args.new)
    lo, hi, oldcap, original = config(args.old)
    if setup != original or start < lo or end > hi or cap > oldcap:
        p.error("Mismatched settings, seeds or decision cap")
    for name, path in (("base", args.old/"base"), ("old", args.old/"soft"), ("refit", args.new/"soft")):
        results = {seed: summarize_episode(path, seed, cap) for seed in range(start, end+1)}
        print(json.dumps(dict(model=name, scenes=len(results), cap=cap,
                              success=[s for s, (ok, _) in results.items() if ok],
                              imminent=[s for s, (_, now) in results.items() if now])))


if __name__ == "__main__":
    main()
