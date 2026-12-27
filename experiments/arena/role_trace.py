"""After the run, exploratory: who does a policy of Ryan think is deciding the direction?

    python experiments/arena/role_trace.py CONFIG.toml --out DIR [run.py's other options]
    python experiments/arena/role_trace.py CONFIG.toml --out DIR --verify PLAIN_DIR

Plays cells exactly as run.py does (it calls run.main; the same seats, loop and files) and adds to
every trip line what was read after each act():

    role        {end: [...]}  the role head of a Ryan model at that end: its estimate, 0 to 1, of
                              the partner's authority (how much the partner decides the direction).
                              One value per point of bar_xy (every 0.2 s and the last decision);
                              the first is null, because the start is recorded before any act.
    role_steps  {end: [...]}  the same at every decision (0.04 s). The head sees the observation
                              of the policy's last new action, so it changes every third decision.
    authority   {end: [...]}  for Ryan's partners with a role: the script's own authority label,
                              per point of bar_xy. His two simple scripts have none.

Reading changes nothing in the play. --verify proves it for a folder: every trip line without these
fields must be, character for character, the line run.py wrote in PLAIN_DIR. See README.md.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import agents
import plan
import run

FIELDS = ("role", "role_steps", "authority")
MARK = "role_trace.json"  # in a folder of traces, so that it is not taken for a plain one
_make_seat, _play_trip, _play_cell = run.make_seat, run.play_trip, run.play_cell


class Traced:
    """A seat that plays as the seat inside it and keeps one reading per act()."""

    def __init__(self, seat, field: str, read):
        self.seat, self.field, self.read, self.steps = seat, field, read, []

    def reset(self, env, end: int, trip) -> None:
        self.steps = []
        self.seat.reset(env, end, trip)

    def act(self, env, obs):
        action = self.seat.act(env, obs)
        self.steps.append(round(float(self.read()), 4))
        return action

    def push(self, obs, actions) -> None:
        self.seat.push(obs, actions)


def traced_seat(cfg: dict, entry: dict):
    seat = _make_seat(cfg, entry)
    if isinstance(seat, agents.RyanRoleSeat):
        return Traced(seat, "authority", lambda: seat.partner.role_target()[0])
    if getattr(getattr(getattr(seat, "agent", None), "actor", None), "aux_dim", 0) > 0:
        return Traced(seat, "role", lambda: seat.agent.role()[0])
    return seat


def traced_trip(env, seats, trip) -> dict:
    t = _play_trip(env, seats, trip)
    every, n = round(1 / (run.BAR_HZ * env.params.decision_dt)), t["decisions"]
    at_bar = [d for d in range(1, n + 1) if d % every == 0 or d == n]  # as play_trip records bar_xy
    if len(at_bar) + 1 != len(t["bar_xy"]):
        raise RuntimeError(f"trip {t['i']}: {len(t['bar_xy'])} bar points, not {len(at_bar) + 1}")
    for end, seat in enumerate(seats):
        if not isinstance(seat, Traced):
            continue
        if len(seat.steps) != n:
            raise RuntimeError(f"trip {t['i']}: {len(seat.steps)} readings in {n} decisions")
        t.setdefault(seat.field, {})[str(end)] = [None, *(seat.steps[d - 1] for d in at_bar)]
        if seat.field == "role":
            t.setdefault("role_steps", {})[str(end)] = seat.steps
    return t


def traced_cell(*job) -> str:
    """run.play_cell with the tracing seats; also what a worker process runs."""
    run.make_seat, run.play_trip = traced_seat, traced_trip
    return _play_cell(*job)


def first_difference(mine: list[str], theirs: list[str]) -> str:
    for i, (a, b) in enumerate(zip(mine, theirs, strict=False)):
        if a != b:
            a, b = json.loads(a), json.loads(b)
            field = next((k for k in (*a, *b) if a.get(k) != b.get(k)), "the text")
            return (
                f"line {i + 1} (scene {a.get('i')}, ends {a.get('ends')}) differs first in {field}"
            )
    return f"{len(mine)} lines here, {len(theirs)} in the plain file, or another cell's header"


def verify(out: Path, plain: Path) -> None:
    """Every traced trip line, without the added fields, against run.py's line of the same cell."""
    cells = trips = traced = 0
    differ, missing = [], []
    for file in sorted(out.glob("*.jsonl")):
        if not (plain / file.name).exists():
            missing.append(file.name)
            continue
        (head, *mine), (theirs_head, *theirs) = (
            f.read_text().splitlines() for f in (file, plain / file.name)
        )
        same_cell = all(
            json.loads(head)[k] == json.loads(theirs_head)[k]
            for k in ("task", "entries", "key", "scenes_per_task")
        )
        stripped = []
        for line in mine:
            t = json.loads(line)
            traced += any(k in t for k in FIELDS)
            stripped.append(json.dumps({k: v for k, v in t.items() if k not in FIELDS}))
        cells, trips = cells + 1, trips + len(mine)
        if not same_cell or stripped != theirs:
            differ.append(f"{file.name}: {first_difference(stripped, theirs)}")
    print(f"{cells} cells, {trips} trips compared with {plain}; {traced} trips carry a trace")
    print(f"cells that differ: {len(differ)}; cells not in the plain folder: {len(missing)}")
    for line in (*differ, *missing):
        print(f"  {line}")
    if differ or missing or not cells:
        raise SystemExit("VERIFY FAILED")
    print("VERIFY PASSED: recording changed no trip line")


def main() -> None:
    args = sys.argv[1:]
    out = Path(args[args.index("--out") + 1]) if "--out" in args[:-1] else None
    if out is None:
        plan.refuse("role_trace.py needs --out DIR")
    if "--verify" in args:
        verify(out, Path(args[args.index("--verify") + 1]))
        return
    playing = not {"--dry-run", "--list-files"} & set(args)
    if (out / "manifest.json").exists() and not (out / MARK).exists():
        plan.refuse(f"{out} holds plain results of run.py; give the traces their own folder")
    if playing:
        out.mkdir(parents=True, exist_ok=True)
        (out / MARK).write_text(json.dumps({"fields": FIELDS, "bar_hz": run.BAR_HZ}) + "\n")
    run.make_seat, run.play_trip, run.play_cell = traced_seat, traced_trip, traced_cell
    run.main()


if __name__ == "__main__":
    main()
