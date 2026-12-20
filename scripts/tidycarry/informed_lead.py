"""Does the more informed robot lead? (AUDIT-SPEC 4.H, H1.) Reads cross_eval OUT.json files played
with sight=R: seats (the H1 matrix) and the robots' own self-play on the same scenes, and prints
per robot and pair type: success, post collisions, informed side wins and mean lead_share.

    python scripts/tidycarry/informed_lead.py --h1 H1.json [H1b.json ...] \
        --self SELF.json [SELF2.json ...] [--alias NAME=ROBOT ...] [--focus ROBOT,...] \
        [--json OUT.json]

Robots. A robot is named by its run folder (RUN/model.zip -> "RUN"; RUN/checkpoints/
model_<N>_steps.zip -> "RUN@<N>"), so the same model has the same name in every file. An H1 seat
NAME is that of its model in the H1 file's meta.sight.seats (with its range and whether it plays
through the mirror); a scripted seat has no robot and its trips are skipped.

Habits (REPORT section 4.4). A robot's habit on a scene is the side of the start-goal line on which
the bar passed the first post (post_side, "left" / "right") in the robot's own sighted self-play on
that scene, blocked scenes only (trip "blocked"), keyed by the scene: the trip's kind, the file's
meta.rules, meta.scenes and scene key, and the seed (seeds repeat across kinds and layouts).
Every robot of the H1 trips must have self-play on each blocked H1 scene, or the files are
refused (self-play there that never reached the post is fine: it only leaves no habit). Self-play = the pairs a == b of a --self file
whose seat is known to play without the mirror at the rules' range (no sight= prefix). A --self
file is a cross_eval OUT.json (seat NAME -> robot from meta.sight.seats when present) or a
val_suite OUT.json (the cross_eval result inside it; NAME -> robot from its "models"). A plain
cross_eval file carries no paths or mirror flags: only its seats named by --alias NAME=ROBOT are
used (each taken as unmirrored at the rules' range). A file with paths is trusted; an --alias that
names one of its seats as another robot is refused (also in --h1 files).
"not_reached" gives no habit; two self-play trips of one robot on one scene that disagree give
none either. A robot through the mirror has its habit flipped (mirror.py: every left/right habit
flipped).

Pair types, from the robot's side (each trip counted once per robot in it):
    "self A+B"    the robot in both seats, ranges A <= B
    "mirror A+B"  the robot (range A) with itself through the mirror (range B)
    "other A+B"   the robot (range A) with another robot (range B)
Ranges are metres ("inf" = no limit; 0 = blind).

Per robot and pair type:
- trips, successes;
- post collisions: trips with a collision with an obstacle (cross_eval post_collision);
- informed side wins: among blocked trips where the two seats' habits are both known and differ,
  and the bar reached the post (post_side left or right), and the pair has an informed seat
  (cross_eval informed_seat), the share whose post_side is the informed seat's habit; shown as
  wins/reached, and the number of disagreeing trips;
- mean lead_share (the informed seat's share of useful work in the 3 s before the post) over the
  trips that have one, with that count.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

FLIP = {"left": "right", "right": "left"}


def robot_id(path: str) -> str:
    p = Path(path)
    if p.parent.name == "checkpoints":
        steps = p.stem.removeprefix("model_").removesuffix("_steps")
        return f"{p.parent.parent.name}@{steps}"
    return p.parent.name


def _result(doc: dict) -> dict:
    """The cross_eval result of a cross_eval or val_suite OUT.json."""
    return doc["cross_eval"] if "cross_eval" in doc and "trips" not in doc else doc


def seat_table(doc: dict, alias: dict) -> dict:
    """{seat NAME: (robot, mirrored, sight range or None)}; robot None for a scripted seat. A file
    with model paths (meta.sight.seats, or a val_suite file's "models") is trusted: an --alias of
    one of its seats to another robot is refused, any other alias has no effect there. Only in a
    plain cross_eval file (no paths, no mirror flags) are seats named, by --alias alone, and
    each such seat is taken to play unmirrored at the rules' range; other seats are unknown."""
    res = _result(doc)
    out = {}
    seats = ((res.get("meta") or {}).get("sight") or {}).get("seats")
    if seats:
        for name, s in seats.items():
            robot = robot_id(s["model"]) if s.get("model") else None
            out[name] = (robot, bool(s["mirror"]), s["range"])
    elif "cross_eval" in doc:  # val_suite: X, its pool and strangers by path
        m = doc.get("models", {})
        if m.get("robot"):
            out[doc["robot"]] = (robot_id(m["robot"]), False, None)
        for group in ("pool", "stranger"):
            for name, path in (m.get(group) or {}).items():
                out[name] = (robot_id(path), False, None)
    else:  # a plain file: only the seats --alias names
        return {name: (robot, False, None) for name, robot in alias.items()}
    for name, robot in alias.items():
        if name in out and out[name][0] != robot:
            raise SystemExit(f"--alias {name}={robot}: the file says seat {name} is "
                             f"{out[name][0]} (its model path); aliases name seats of plain "
                             "files only")
    return out


def layout(doc: dict) -> tuple:
    """(rules, scenes) of a file: with the trip's kind and seed they name its scene."""
    meta = _result(doc).get("meta") or {}
    if "rules" not in meta or "scenes" not in meta:
        raise SystemExit("a file has no meta.rules / meta.scenes: cannot tell which scenes its "
                         "seeds are")
    return meta["rules"], meta["scenes"]


def scene_key(doc: dict, t: dict) -> tuple:
    """(kind, rules, scenes, key, seed): seeds repeat across kinds (T1 / T4) and layouts (spec /
    historical); the file's scene key (cross_eval --key) is kept too, so a self-play file on
    another key is never matched by accident."""
    key = _result(doc).get("key", doc.get("key"))
    if key is None:
        raise SystemExit("a file has no scene key (cross_eval \"key\"): cannot tell which "
                         "scenes its seeds are")
    return (t["kind"], *layout(doc), key, t["seed"])


def self_play(self_docs: list[dict], alias: dict) -> tuple[dict, dict]:
    """(habits, played): habits {robot: {scene key: "left" / "right"}} from own sighted
    self-play (module doc); played {robot: {scene keys}}: every blocked scene the robot has such
    self-play on, with or without a habit (it may not have reached the post)."""
    seen = defaultdict(lambda: defaultdict(set))
    for doc in self_docs:
        table = seat_table(doc, alias)
        for t in _result(doc)["trips"]:
            if t["a"] != t["b"] or not t.get("blocked") or t["a"] not in table:
                continue
            robot, mirrored, r = table[t["a"]]
            if robot is None or mirrored or r is not None:
                continue
            side = t.get("post_side")
            seen[robot][scene_key(doc, t)].add(side if side in FLIP else None)
    habit = {robot: {k: next(iter(s)) for k, s in by.items() if len(s) == 1 and None not in s}
             for robot, by in seen.items()}
    return habit, {robot: set(by) for robot, by in seen.items()}


def habits(self_docs: list[dict], alias: dict) -> dict:
    return self_play(self_docs, alias)[0]


def check_coverage(h1_docs: list[dict], played: dict, alias: dict) -> None:
    """Refuse H1 files whose robots have no self-play on the H1 trips' own blocked scenes (same
    kind, layout, key and seed): without it no habit can be known, and the table would show no
    disagreement where nothing was matched. A robot with self-play there but no habit (post not
    reached, or two self-play trips disagreeing) is fine."""
    missing = defaultdict(lambda: [0, 0])
    for doc in h1_docs:
        table = seat_table(doc, alias)
        for t in _result(doc)["trips"]:
            a, b = table.get(t["a"]), table.get(t["b"])
            if a is None or b is None or a[0] is None or b[0] is None or not t.get("blocked"):
                continue
            key = scene_key(doc, t)
            for robot in {a[0], b[0]}:
                c = missing[robot]
                c[0], c[1] = c[0] + 1, c[1] + (key not in played.get(robot, ()))
    bad = {r: c for r, c in missing.items() if c[1]}
    if bad:
        raise SystemExit("no self-play on the H1 scenes (kind, rules, scenes, key, seed) for: "
                         + ", ".join(f"{r} ({c[1]} of {c[0]} blocked trips)"
                                     for r, c in sorted(bad.items()))
                         + "; give self-play files on the same scenes")


def _r(x) -> str:
    return "inf" if x is None else f"{x:g}"


def pair_types(seats: list[tuple]) -> dict:
    """{robot: pair type} of one trip; seats [(robot, mirrored, range) per seat], range from the
    trip's seat_ranges."""
    (ra, ma, xa), (rb, mb, xb) = seats
    if ra == rb:
        if ma != mb:  # the robot and its mirror
            own, other = (xa, xb) if not ma else (xb, xa)
            return {ra: f"mirror {_r(own)}+{_r(other)}"}
        lo, hi = sorted((xa, xb), key=lambda v: float("inf") if v is None else v)
        return {ra: f"self {_r(lo)}+{_r(hi)}"}
    return {ra: f"other {_r(xa)}+{_r(xb)}", rb: f"other {_r(xb)}+{_r(xa)}"}


def _post_collision(t: dict) -> bool:
    if "post_collision" in t:
        return bool(t["post_collision"])
    return t["outcome"] == "collision" and any("obstacle_" in b for b in t.get("bumped", []))


def tally(h1_docs: list[dict], habit: dict, alias: dict) -> dict:
    """{(robot, pair type): counts} over the H1 trips."""
    out = defaultdict(lambda: {"trips": 0, "success": 0, "post_collisions": 0, "disagree": 0,
                               "reached": 0, "informed_wins": 0, "lead_share": []})
    for doc in h1_docs:
        res = _result(doc)
        if not ((res.get("meta") or {}).get("sight")):
            raise SystemExit("an --h1 file has no meta.sight: play it with cross_eval sight= seats")
        table = seat_table(doc, alias)  # trusts the H1 paths; a conflicting alias is refused
        for t in res["trips"]:
            a, b = table.get(t["a"]), table.get(t["b"])
            if a is None or b is None or a[0] is None or b[0] is None:
                continue  # a scripted seat, or a seat without a robot
            ranges = t["seat_ranges"]
            seats = [(a[0], a[1], ranges[0]), (b[0], b[1], ranges[1])]
            hab = [habit.get(r, {}).get(scene_key(doc, t)) for r, _, _ in seats]
            hab = [FLIP.get(h) if m and h else h for h, (_, m, _) in zip(hab, seats, strict=True)]
            inf = t.get("informed_seat")
            dis = bool(t.get("blocked")) and None not in hab and hab[0] != hab[1]
            reached = dis and t.get("post_side") in FLIP and inf is not None
            for robot, kind in pair_types(seats).items():
                c = out[(robot, kind)]
                c["trips"] += 1
                c["success"] += t["outcome"] == "success"
                c["post_collisions"] += _post_collision(t)
                c["disagree"] += dis
                c["reached"] += reached
                c["informed_wins"] += reached and t["post_side"] == hab[inf]
                if t.get("lead_share") is not None:
                    c["lead_share"].append(t["lead_share"])
    return out


def rows(counts: dict, focus: set | None) -> list[dict]:
    out = []
    for (robot, kind), c in sorted(counts.items()):
        if focus and robot not in focus:
            continue
        ls = c["lead_share"]
        out.append({"robot": robot, "pair_type": kind, "trips": c["trips"],
                    "success": c["success"], "post_collisions": c["post_collisions"],
                    "disagree": c["disagree"], "reached": c["reached"],
                    "informed_wins": c["informed_wins"],
                    "informed_win_share": (round(c["informed_wins"] / c["reached"], 4)
                                           if c["reached"] else None),
                    "lead_share_mean": round(sum(ls) / len(ls), 4) if ls else None,
                    "lead_share_n": len(ls)})
    return out


def show(table: list[dict]) -> None:
    print(f"{'robot':<24} {'pair type':<16} {'success':>10} {'post coll':>9} "
          f"{'informed side wins':>22} {'lead_share':>16}")
    for r in table:
        win = (f"{r['informed_wins']}/{r['reached']} ({r['informed_win_share']:.0%})"
               if r["reached"] else "-")
        win += f" of {r['disagree']}"
        ls = (f"{r['lead_share_mean']:.2f} (n {r['lead_share_n']})"
              if r["lead_share_mean"] is not None else "-")
        print(f"{r['robot']:<24} {r['pair_type']:<16} {r['success']:>4}/{r['trips']:<5} "
              f"{r['post_collisions']:>9} {win:>22} {ls:>16}")


def main(argv: list[str] | None = None) -> list[dict]:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--h1", nargs="+", required=True, help="cross_eval OUT.json with sight= seats")
    ap.add_argument("--self", dest="self_", nargs="+", required=True,
                    help="cross_eval or val_suite OUT.json with the robots' own self-play")
    ap.add_argument("--alias", nargs="*", default=[], help="NAME=ROBOT for a --self seat")
    ap.add_argument("--focus", default=None, help="ROBOT,...: print only these robots")
    ap.add_argument("--json", default=None, help="also write the rows here")
    a = ap.parse_args(argv)
    alias = {}
    for x in a.alias:
        name, sep, robot = x.partition("=")
        if not sep or not name or not robot:
            raise SystemExit(f"--alias {x!r}: expected NAME=ROBOT")
        alias[name] = robot
    load = [json.loads(Path(p).read_text()) for p in a.self_]
    h1 = [json.loads(Path(p).read_text()) for p in a.h1]
    habit, played = self_play(load, alias)
    for doc in h1:
        if not ((_result(doc).get("meta") or {}).get("sight")):
            raise SystemExit("an --h1 file has no meta.sight: play it with cross_eval sight= seats")
    check_coverage(h1, played, alias)
    table = rows(tally(h1, habit, alias),
                 None if a.focus is None else {f for f in a.focus.split(",") if f})
    print("habits (blocked scenes with a known side): "
          + ", ".join(f"{r} {len(h)}" for r, h in sorted(habit.items())))
    show(table)
    if a.json:
        Path(a.json).write_text(json.dumps(table, indent=1))
    return table


if __name__ == "__main__":
    main(sys.argv[1:])
