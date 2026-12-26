"""Print results from the published tables. No checkpoints or simulator needed."""
import csv
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "results"


def read(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def groups(rows, *keys):
    result = defaultdict(list)
    for row in rows:
        result[tuple(row[k] for k in keys)].append(row)
    return result


def fraction(rows, column="success"):
    values = [int(r[column]) for r in rows]
    if not values or not set(values) <= {0, 1}:
        raise ValueError(column)
    return f"{sum(values)}/{len(values)}"


def main():
    pot = read(ROOT.parent / "coop_lift" / "pot_results.csv")
    for (method,), rows in groups(pot, "method").items():
        assert len({(r["seed"], r["partner"]) for r in rows}) == len(rows) == 24
        assert all(int(r["trials"]) == 30 for r in rows)
        wins = sum(int(r["successes"]) for r in rows)
        print("Pot carry", method, f"{wins}/720 ({wins/720:.1%})")

    comm = DATA / "communication"
    for (task,), rows in groups(read(comm / "scenes.csv"), "task").items():
        assert len(rows) == 50 and {int(r["scene"]) for r in rows} == set(range(1000, 1050))
        print(task)
        for col in ["independent", "command_sharing", "centralized"]:
            delta = [int(r[col]) - int(r["independent"]) for r in rows]
            print(" ", col, fraction(rows, col), "gained", delta.count(1), "lost", delta.count(-1))
        for col in ["sub_DD", "sub_ED", "sub_DE", "sub_EE"]:
            print(" ", col, fraction(rows, col))

    for pair, rows in groups(read(comm / "replays.csv"), "task", "pair").items():
        valid = [r for r in rows if r["recorded"] == r["replay"]]
        print("Replay", *pair, "reproduced", len(valid), "of", len(rows))
        for col in ["replay", "idle0", "idle1", "padded", "late0", "late1"]:
            print(" ", col, fraction(valid, col))

    for file, labels in [
        (DATA / "lift_seed200.csv", ("condition",)),
        (DATA / "place_food_timing.csv", ("condition",)),
        (comm / "channels.csv", ("run", "mode")),
    ]:
        print(file.stem)
        for key, rows in groups(read(file), *labels).items():
            assert len(rows) == len({r["scene"] for r in rows})
            print(" ", *key, fraction(rows))


if __name__ == "__main__":
    main()
