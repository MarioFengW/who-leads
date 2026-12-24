"""Same-line references on the E2 scenes. Added after reading E1-E3: context, not a test."""

from __future__ import annotations

import json
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import harness  # noqa: E402, F401
import run  # noqa: E402

PAIRS = {
    "P3S x P3S": [("ryan:P3S_s72", "ryan:P3S_s73"), ("ryan:P3S_s78", "ryan:P3S_s79")],
    "S2IB x S2IB": [("ryan:S2IB_s52", "ryan:S2IB_s53"), ("ryan:S2IB_s66", "ryan:S2IB_s67")],
    "G2 x W4c": [("lucas:LG_G2_s1", "lucas:LG_W4c_s1")],
}


def one(job: tuple[str, str, str, str]) -> tuple[str, str, list[str]]:
    import harness as h

    group, task, a, b = job
    return group, task, [t.outcome for t in h.play(a, b, task, run.N)]


def main() -> None:
    jobs = [
        (g, task, *order)
        for task in ("T8", "T4", "T1")
        for g, pairs in PAIRS.items()
        for a, b in pairs
        for order in ((a, b), (b, a))
    ]
    out: dict[str, Counter] = {}
    with ProcessPoolExecutor(10, initializer=run._low_priority) as ex:
        for group, task, outcomes in ex.map(one, jobs):
            out.setdefault(f"{task} {group}", Counter()).update(outcomes)
    path = HERE / "results" / "references.json"
    path.write_text(json.dumps(out, indent=1), encoding="utf-8")
    for k, c in sorted(out.items()):
        n = sum(c.values())
        print(f"{k:16s} n={n:3d} success {100 * c['success'] / n:5.1f}%  {dict(c)}")


if __name__ == "__main__":
    main()
