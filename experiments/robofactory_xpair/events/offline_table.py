"""Aggregate offline_retrain.sh CSVs: paired hold/close over 5 seeds and forced-event displacement."""
import csv, sys
from collections import defaultdict
from pathlib import Path
import numpy as np

root = Path(sys.argv[1])
names = sorted({p.name.rsplit("_s", 1)[0] for p in root.glob("*_s*.csv")})
modes = ["base", "prior", "soft", "map", "multi", "oracle", "force_none", "force_close"]
print("| adapter | " + " | ".join(modes) + " | forced close−none drop (median) | soft MSE | oracle MSE |")
print("|---" * (len(modes) + 4) + "|")
for n in names:
    both, drops, mse = defaultdict(int), [], defaultdict(list)
    files = sorted(root.glob(f"{n}_s*.csv"))
    for f in files:
        rows = list(csv.DictReader(open(f)))
        by = defaultdict(list)
        for r in rows:
            by[r["mode"]].append(r)
        for m, g in by.items():
            thr = np.array([float(r["actual_drop"]) for r in g[1::2]]) * .5
            early = np.array([float(r["proposed_drop"]) for r in g[::2]]) < thr
            ready = np.array([float(r["proposed_drop"]) for r in g[1::2]]) >= thr
            both[m] += int((early & ready).sum())
            mse[m] += [float(r["mse"]) for r in g]
        drops += list(np.array([float(r["proposed_drop"]) for r in by["force_close"]]) -
                      np.array([float(r["proposed_drop"]) for r in by["force_none"]]))
    tot = 5 * len(files)
    print(f"| {n} | " + " | ".join(f"{both[m]}/{tot}" for m in modes) +
          f" | {np.median(drops):.3f} | {np.mean(mse['soft']):.4f} | {np.mean(mse['oracle']):.4f} |")
