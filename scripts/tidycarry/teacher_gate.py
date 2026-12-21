"""Gate of the C2 teacher prototype (team proposal C2): scripted `easy` success of a --teacher-input
run on its training partners, from its outcomes.jsonl (the last --last rows with easy trips), and
optionally of a control run (the same recipe without --teacher-input) for comparison.

    python scripts/tidycarry/teacher_gate.py TEACHER_RUN [--control CONTROL_RUN] [--last 3] \
        [--bar 0.6] [--json OUT.json]

Pass: rate >= --bar (proposal: 60%) and, with --control, above the control's rate. Training trips
are stochastic actions, so this reads the training rate (what the proposal's gate names), not an
evaluation.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from teacher import gate


def read(run: str) -> list[dict]:
    return [json.loads(x) for x in (Path(run) / "outcomes.jsonl").read_text().splitlines() if x]


def main(argv: list[str] | None = None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("teacher_run")
    ap.add_argument("--control", default="")
    ap.add_argument("--last", type=int, default=3)
    ap.add_argument("--bar", type=float, default=0.6)
    ap.add_argument("--style", default="easy")
    ap.add_argument("--json", default="")
    a = ap.parse_args(argv)
    t = gate(read(a.teacher_run), a.style, a.last)
    out = {"teacher": t, "bar": a.bar}
    ok = t["rate"] is not None and t["rate"] >= a.bar
    if a.control:
        c = gate(read(a.control), a.style, a.last)
        out["control"] = c
        ok = ok and c["rate"] is not None and t["rate"] > c["rate"]
    out["pass"] = ok
    if a.json:
        Path(a.json).write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
    return out


if __name__ == "__main__":
    main()
