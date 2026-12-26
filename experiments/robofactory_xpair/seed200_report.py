"""Summarize matched seed-200 pairs and count recoveries after decision 100."""
import re
from pathlib import Path

ROOT = Path.home() / "rf_logs/rx/seed200"


def outcome(folder, scene, cap):
    path = folder / f"{scene}.txt"
    if not path.exists() or not path.stat().st_size:
        return None
    status = path.read_text().strip()
    log = path.with_suffix(".log").read_text().splitlines()
    match = re.fullmatch(r"iterations (\d+) env_steps \d+", log[-2])
    if not match or status not in ("0", "1") or log[-1] != ("success" if status == "1" else "failed"):
        raise ValueError(f"Inconsistent result for {path}")
    steps = int(match[1])
    if status == "0" and steps == cap + 1:
        return 0
    if status == "1" and 1 <= steps <= cap:
        return steps
    raise ValueError(f"Unexpected decision count for {path}")


def main():
    for cond, n, cap in [("normal", 50, 100), ("late1", 30, 100), ("slow1", 30, 200)]:
        pairs = []
        for scene in range(1000, 1000 + n):
            pair = [outcome(ROOT / f"{name}_{cond}", scene, cap) for name in ("LS", "RX")]
            if None not in pair:
                pairs.append(pair)
        if len(pairs) != n:
            print(cond, f"{len(pairs)}/{n} matched scenes complete")
            continue
        for limit in sorted({100, cap}):
            ls, rx = zip(*[(int(0 < a <= limit), int(0 < b <= limit)) for a, b in pairs])
            diff = [b - a for a, b in zip(ls, rx)]
            print(cond, limit, f"LS {sum(ls)}/{n} RX {sum(rx)}/{n}",
                  f"RX wins {diff.count(1)} losses {diff.count(-1)}")
        if cap > 100:
            for name, times in zip(("LS", "RX"), zip(*pairs)):
                print(name, "recovered after 100", [1000+i for i, t in enumerate(times) if t > 100])


if __name__ == "__main__":
    main()
