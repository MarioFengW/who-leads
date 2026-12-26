"""Summarize complete matched evaluation runs without dropping missing episodes."""
import argparse
import json
from pathlib import Path
from statistics import mean

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("root", type=Path)
args = p.parse_args()
rows = {}
for mode in ("first", "mean", "guided"):
    folder = args.root / mode
    results = {f.stem: int(f.read_text()) for f in folder.glob("*.txt")}
    if not results or not set(results.values()) <= {0, 1}:
        raise ValueError(f"Missing or invalid outcomes in {folder}")
    if rows and results.keys() != rows["first"].keys():
        raise ValueError("Unmatched seeds")
    rows[mode] = results
    traces = []
    for seed in results:
        records = [json.loads(line[3:]) for line in (folder / f"{seed}.log").read_text().splitlines()
                   if line.startswith("CG ")]
        if not records:
            raise ValueError(f"No trace in {folder} for {seed}")
        traces.extend(records)
    print(mode, f"{sum(results.values())}/{len(results)}",
          f"changed={mean(t['chosen'] != 0 for t in traces):.1%}",
          f"spread={mean(t['spread'] for t in traces):.4f}")
for baseline in ("first", "mean"):
    delta = [v - rows[baseline][s] for s, v in rows["guided"].items()]
    print(f"guided vs {baseline} wins={delta.count(1)} losses={delta.count(-1)} ties={delta.count(0)}")
