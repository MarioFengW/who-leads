"""Report all matched outcomes and decision-level differences for the tested modes."""
import argparse
import json
from pathlib import Path
from statistics import mean


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    root = p.parse_args().root
    params = (root / "run.txt").read_text().splitlines()[0]
    modes, tail = params.removeprefix("modes=").split(" seeds=")
    start, end = map(int, tail.split()[0].split(".."))
    outcomes = {}
    for mode in modes.split():
        results, traces = [], []
        for seed in range(start, end+1):
            folder = root / mode
            results.append(int((folder / f"{seed}.txt").read_text()))
            with open(folder / f"{seed}.log") as log:
                steps = [json.loads(s[6:]) for s in log if s.startswith("EVENT ")]
            if not steps or any(t["mode"] != mode for t in steps):
                raise ValueError(f"Missing or mismatched trace for {mode} {seed}")
            traces.extend(steps)
        if not set(results) <= {0, 1}:
            raise ValueError("Invalid outcome")
        outcomes[mode] = results
        print(mode, f"{sum(results)}/{len(results)}", "actions", len(traces))
        if mode == "multi":
            print("mean normalized spread", mean(t["spread"] for t in traces),
                  "retained mass", mean(t["mass"] for t in traces),
                  "non-MAP fraction", mean(t["event"] != t["prob"].index(max(t["prob"])) for t in traces))
    for mode, control in (("soft", "base"), ("soft", "prior"), ("multi", "map"),
                          ("multi", "soft"), ("plan", "soft")):
        if {mode, control} <= outcomes.keys():
            d = [x-y for x, y in zip(outcomes[mode], outcomes[control])]
            print(mode, "vs", control, "wins", d.count(1), "losses", d.count(-1), "ties", d.count(0))


if __name__ == "__main__":
    main()
