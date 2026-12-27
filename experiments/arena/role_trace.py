"""After the run, exploratory: replay the arena's trips and keep what happened along each one.

    python experiments/arena/role_trace.py CONFIG.toml --out DIR [run.py's other options]
    python experiments/arena/role_trace.py CONFIG.toml --out DIR --verify PLAIN_DIR
    python experiments/arena/role_trace.py --dump DIR/CELL.npz TRIP

Plays cells exactly as run.py does (it calls run.main: the same seats, loop and files) and writes
next to every DIR/CELL.jsonl a DIR/CELL.npz. The trip lines of the .jsonl are run.py's own, with
nothing added. The .npz holds, per trip, one row per point of bar_xy: the state after reset, then
after every 5th decision (0.2 s) and after the last one. All arrays are float32; `load` splits
them into trips. World frame, SI units, end 0 before end 1:

    t            ()      seconds since the start
    bar          (3,)    bar centre x, y and yaw
    bar_vel      (3,)    its vx, vy and yaw rate
    robot_pose   (2, 3)  each base's x, y, yaw
    robot_vel    (2, 3)  each base's vx, vy, yaw rate
    action       (2, 3)  what each seat gave the env at the decision that ends here, before the
                         env's clip to [-1, 1]; action_mean: the mean since the row before
    force        (2, 3)  the force each wrist puts on the bar, as the env computes it
    wrench_norm  (2, 2)  |F| and |M| of each wrist after the last substep. A grip lets go when one
                         stays above the limit (meta "detach": 22 N, 3.8 N.m) for 0.02 s
    wrench_peak  (2, 2)  the largest |F| and |M| of any substep since the row before
    goal_dist    ()      from the bar centre to the goal
    contact      (3,)    touches begun, collisions and seconds of contact so far
    role         (2,)    a model of Ryan: its role head, 0 to 1, its estimate of how much the
                         partner decides the direction (of the observation of its last new action:
                         it holds an action for 3 decisions)
    script       (2, 6)  a partner of Ryan with a role: its own authority and effort labels, the
                         side it wants (-1 left, +1 right), whether it has an intent, its mode
                         (0 lead, 1 follow, 2 hesitate, 3 stall) and the obstacle it is deciding on
                         (-1 none). The sides forced on it are in the trip's "forced_sides"
    guess        (2, 3)  a model of Lucas with a guess head: its guess of the partner's mean action
                         (forward, left, turn) over the next guess_ahead decisions (25 = 1 s), in
                         the model's own bar frame (through the mirror if the seat is mirrored).
                         Only a model trained with guess_feed acts on it; meta "seats" has both

NaN where a seat has no such value, and in the first row for whatever needs an action. An array no
seat of the cell fills is left out. Each trip also carries its line of the .jsonl without bar_xy,
and the cell its scenes (goal, start, obstacles, walls) and the header of its .jsonl.

Reading changes nothing in the play. --verify proves it for a folder: every trip line must be,
character for character, the line run.py wrote in PLAIN_DIR, the manifests must name the same
config, key, cells, versions and model files, and every .npz must fit its .jsonl. A finished cell
whose .npz is missing or does not fit is never skipped: the run is refused. See README.md.
"""

from __future__ import annotations

import argparse
import json
import sys
import types
import zipfile
from pathlib import Path

import agents
import numpy as np
import plan
import run
import torch

from who_leads.rolecarry.partners import STALL

STATE = ("t", "bar", "bar_vel", "robot_pose", "robot_vel", "action", "action_mean", "force")
STATE += ("wrench_norm", "wrench_peak", "goal_dist", "contact")
SEAT = {"role": (), "script": (6,), "guess": (3,)}  # read from a seat: the shape for one end
MARK = "role_trace.json"  # in a folder of traces, so that it is not taken for a plain one
_make_seat, _play_trip, _play_cell = run.make_seat, run.play_trip, run.play_cell
_cell: dict = {}  # the cell this process is playing: what write_cell needs, and its trips so far


class TracedEnv(run.TidyCarryEnv):
    """The arena's env. reset and step are the env's own; what they return is then kept."""

    seats = ()

    def reset(self, **kwargs):
        obs, info = super().reset(**kwargs)
        self.every = round(1 / (run.BAR_HZ * self.params.decision_dt))  # as play_trip
        self.rows, self.acts, self.n = [], [], 0
        self.peak = np.full((2, 2), np.nan)
        self.keep(info)
        return obs, info

    def step(self, actions):
        out = super().step(actions)
        info, done = out[4], out[2] or out[3]
        self.n += 1
        self.acts.append(np.array(actions, float))
        self.peak = np.fmax(self.peak, info["peak_wrench_norm"])
        if self.n % self.every == 0 or done:  # as play_trip records bar_xy
            self.keep(info)
        return out

    def keep(self, info: dict) -> None:
        acts = self.acts or [np.full((2, 3), np.nan)]
        row = {
            "t": info["time"],
            "bar": (*info["bar_pos"][:2], info["bar_yaw"]),
            "bar_vel": (*info["bar_lin_vel"][:2], info["bar_ang_vel"][2]),
            "robot_pose": info["robot_pose"],
            "robot_vel": info["robot_vel"],
            "action": acts[-1],
            "action_mean": np.mean(acts, axis=0),
            "force": info["wrench"][:, :3],
            "wrench_norm": info["wrench_norm"],
            "wrench_peak": self.peak,
            "goal_dist": info["goal_distance"],
            "contact": (info["touch_count"], info["collision_count"], info["contact_time"]),
        }
        seats = [read_seat(seat) if self.n else {} for seat in self.seats]
        for field, shape in SEAT.items():
            row[field] = [s.get(field, np.full(shape, np.nan)) for s in seats]
        self.rows.append({k: np.array(v, np.float32) for k, v in row.items()})
        self.acts, self.peak = [], np.full((2, 2), np.nan)


def read_seat(seat) -> dict:
    """What a seat holds after its last act(). Nothing here plays, draws or writes."""
    if isinstance(seat, agents.RyanRoleSeat):
        p = seat.partner
        mode = STALL if p.silent else p.mode
        return {"script": (*p.role_target(), p.side, p.has_intent, mode, p.cur_j)}
    if getattr(getattr(getattr(seat, "agent", None), "actor", None), "aux_dim", 0) > 0:
        return {"role": seat.agent.role()[0]}
    if getattr(seat, "seen", None) is not None:
        policy = seat.seat.model.policy
        with torch.no_grad():
            return {"guess": policy.guess(policy.obs_to_tensor(seat.seen)[0])[0].numpy()}
    return {}


def traced_seat(cfg: dict, entry: dict):
    """run.make_seat's seat. Of a model of Lucas with a guess head, the input of each predict()
    is also kept, so that the head can be read on it afterwards."""
    seat = _make_seat(cfg, entry)
    seat.traced = {"id": entry["id"], "kind": entry["kind"]}
    model = getattr(getattr(seat, "seat", None), "model", None)
    if model is not None:
        guess = hasattr(model.policy, "guess")
        about = {k: seat.seat.cfg.get(k) for k in ("guess_coef", "guess_ahead", "guess_feed")}
        seat.traced |= {"mirrored": bool(seat.seat.mirrored), "guess_head": guess, **about}
        if guess:
            predict, seat.seen = model.predict, None

            def watched(x, **kwargs):
                seat.seen = np.array(x)
                return predict(x, **kwargs)

            model.predict = watched
    return seat


def traced_trip(env, seats, trip) -> dict:
    env.seats = seats
    t = _play_trip(env, seats, trip)
    if len(env.rows) != len(t["bar_xy"]):
        raise RuntimeError(f"trip {t['i']}: {len(env.rows)} rows for {len(t['bar_xy'])} bar points")
    line = {"task": env.scene.task, "ends": [seat.traced["id"] for seat in seats], **t}
    del line["bar_xy"]
    forced = {
        str(end): {str(j): side for j, side in seat.partner.forced_sides.items()}
        for end, seat in enumerate(seats)
        if isinstance(seat, agents.RyanRoleSeat)
    }
    _cell["trips"].append((line | ({"forced_sides": forced} if forced else {}), env.rows))
    _cell["scenes"][t["i"]] = env.scene.to_json()
    _cell["seats"] |= {seat.traced["id"]: seat.traced for seat in seats}
    if len(_cell["trips"]) == _cell["n"]:  # the last trip: the .npz is there before the .jsonl
        write_cell(env.params)
    return t


def write_cell(params) -> None:
    trips, scenes = _cell["trips"], _cell["scenes"]
    rows = [row for _, trip_rows in trips for row in trip_rows]
    arrays = {field: np.stack([row[field] for row in rows]) for field in (*STATE, *SEAT)}
    arrays = {k: v for k, v in arrays.items() if k in STATE or not np.isnan(v).all()}
    meta = {
        "cell": _cell["name"],
        "header": _cell["header"],
        "seats": _cell["seats"],
        "seconds_per_decision": params.decision_dt,
        "decisions_per_row": round(1 / (run.BAR_HZ * params.decision_dt)),
        "detach": {"force": params.detach_force, "moment": params.detach_moment},
        "detach_seconds": params.detach_time,
        "fields": {k: list(v.shape[1:]) for k, v in arrays.items()},
    }
    path = _cell["out"] / f"{_cell['name']}.npz"
    with open(path.with_suffix(".npz.part"), "wb") as f:
        np.savez_compressed(
            f,
            meta=np.array(json.dumps(meta)),
            trips=np.array([json.dumps(line) for line, _ in trips]),
            offsets=np.cumsum([0, *(len(trip_rows) for _, trip_rows in trips)]),
            scene_i=np.array(sorted(scenes)),
            scenes=np.array([json.dumps(scenes[i]) for i in sorted(scenes)]),
            **arrays,
        )
    path.with_suffix(".npz.part").replace(path)
    _cell["written"] = True


def traced_cell(cfg: dict, cell, out: Path, header: dict) -> str:
    """run.play_cell with the env and seats that keep; also what a worker process runs."""
    run.make_seat, run.play_trip, run.TidyCarryEnv = traced_seat, traced_trip, TracedEnv
    _cell.clear()
    _cell.update(
        name=cell.name,
        out=out,
        header=header,
        n=len(cell.orders) * cfg["scenes_per_task"],
        trips=[],
        scenes={},
        seats={},
    )
    line = _play_cell(cfg, cell, out, header)
    if not _cell.get("written"):
        raise RuntimeError(f"{cell.name}: played, but no .npz was written")
    return line


def load(path) -> dict:
    """One cell: {"meta": dict, "scenes": {scene number: dict}, "trips": [dict, ...]}. A trip is
    its line of the .jsonl without bar_xy, plus one array per field; first axis: the rows."""
    with np.load(path) as z:
        meta, offsets = json.loads(str(z["meta"])), z["offsets"]
        scenes = {int(i): json.loads(s) for i, s in zip(z["scene_i"], z["scenes"], strict=True)}
        arrays = {k: z[k] for k in meta["fields"]}  # read once: z[k] unpacks the whole array
        lines = [json.loads(line) for line in z["trips"]]
    if any(len(v) != offsets[-1] for v in arrays.values()):
        raise ValueError(f"{path}: arrays and offsets do not have the same number of rows")
    trips = [
        line | {k: v[a:b] for k, v in arrays.items()}
        for line, a, b in zip(lines, offsets[:-1], offsets[1:], strict=True)
    ]
    return {"meta": meta, "scenes": scenes, "trips": trips}


def dump(path: str, number: int) -> None:
    """One trip as text: the cell, its seats, the trip's line, its scene, then every row."""
    cell = load(path)
    trip, fields = cell["trips"][number], cell["meta"]["fields"]
    for part in cell["meta"].values():
        print(json.dumps(part))
    print(json.dumps({k: v for k, v in trip.items() if k not in fields}))
    print(json.dumps(cell["scenes"][trip["i"]]))
    for r in range(len(trip["t"])):
        print(json.dumps({k: np.round(trip[k][r].astype(float), 4).tolist() for k in fields}))


def first_difference(mine: list[str], theirs: list[str]) -> str:
    for i, (a, b) in enumerate(zip(mine, theirs, strict=False)):
        if a != b:
            a, b = json.loads(a), json.loads(b)
            field = next((k for k in (*a, *b) if a.get(k) != b.get(k)), "the text")
            return (
                f"line {i + 1} (scene {a.get('i')}, ends {a.get('ends')}) differs first in {field}"
            )
    return f"{len(mine)} lines here, {len(theirs)} in the plain file, or another cell's header"


def misfit(file: Path) -> str | None:
    """How the .npz of a finished cell fails to be the traces of its .jsonl; None if it fits."""
    if not file.with_suffix(".npz").exists():
        return "no .npz"
    head, *lines = file.read_text().splitlines()
    try:
        cell = load(file.with_suffix(".npz"))
    except (OSError, ValueError, KeyError, zipfile.BadZipFile) as e:
        return f"the .npz cannot be read ({type(e).__name__})"
    if cell["meta"]["header"] != json.loads(head):
        return "the .npz has another header"
    if len(cell["trips"]) != len(lines):
        return f"{len(cell['trips'])} trips in the .npz, {len(lines)} lines"
    for k, (trip, line) in enumerate(zip(cell["trips"], map(json.loads, lines), strict=True)):
        bar = np.array(line.pop("bar_xy"))
        if any(trip.get(key) != value for key, value in line.items()):
            return f"trip {k}: not the trip of line {k + 2}"
        if trip["bar"].shape != (len(bar), 3) or trip["t"].shape != (len(bar),):
            return f"trip {k}: {len(trip['t'])} rows for {len(bar)} points of bar_xy"
        if not (np.isfinite(trip["bar"]).all() and np.isfinite(trip["t"]).all()):
            return f"trip {k}: a time or bar value is not a number"
        if np.abs(trip["bar"][:, :2] - bar).max() > 6e-4:
            return f"trip {k}: its rows are not the points of bar_xy"
        if abs(float(trip["t"][-1]) - line["time"]) > 6e-4:
            return f"trip {k}: ends at {trip['t'][-1]:.3f} s, the line says {line['time']}"
    return None


def verify(out: Path, plain: Path) -> None:
    """Every trip line against run.py's line of the same cell, and every .npz against its lines."""
    cells = trips = 0
    differ, missing = [], []
    a, b = (json.loads((d / "manifest.json").read_text()) for d in (out, plain))
    unequal = [k for k in sorted({*a, *b}) if k != "commit" and a.get(k) != b.get(k)]
    print(f"manifests: {a['commit']} here, {b['commit']} plain; unequal otherwise: {unequal}")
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
        cells, trips = cells + 1, trips + len(mine)
        if not same_cell or mine != theirs:
            differ.append(f"{file.name}: {first_difference(mine, theirs)}")
        elif wrong := misfit(file):
            differ.append(f"{file.name}: {wrong}")
    print(f"{cells} cells, {trips} trips compared with {plain}")
    print(f"cells that differ: {len(differ)}; cells not in the plain folder: {len(missing)}")
    for line in (*differ, *missing):
        print(f"  {line}")
    if differ or missing or unequal or not cells:
        raise SystemExit("VERIFY FAILED")
    print("VERIFY PASSED: recording changed no trip line, and every .npz fits its lines")


def check_out(out: Path, playing: bool) -> None:
    """Before run.main touches its folder: no plain results in it, and no finished cell without
    its traces (run.main skips a cell that has its .jsonl)."""
    if (out / "manifest.json").exists() and not (out / MARK).exists():
        plan.refuse(f"{out} holds plain results of run.py; give the traces their own folder")
    bad = [f"{f.name}: {wrong}" for f in sorted(out.glob("*.jsonl")) if (wrong := misfit(f))]
    if bad:
        plan.refuse(f"finished cells without their traces; delete these .jsonl to replay: {bad}")
    if playing:
        out.mkdir(parents=True, exist_ok=True)
        (out / MARK).write_text(json.dumps({"fields": [*STATE, *SEAT]}) + "\n")


class Parser(argparse.ArgumentParser):
    """run.main's parser: the folder run.main will use is checked as soon as it has parsed it."""

    def parse_args(self, *args, **kwargs):
        a = super().parse_args(*args, **kwargs)
        if not a.list_files:
            check_out(Path(a.out), playing=not a.dry_run)
        return a


def main() -> None:
    if sys.argv[1:2] == ["--dump"]:
        dump(sys.argv[2], int(sys.argv[3]))
        return
    if "--verify" in sys.argv:
        ap = argparse.ArgumentParser(allow_abbrev=False)
        ap.add_argument("config")
        ap.add_argument("--out", required=True)
        ap.add_argument("--verify", required=True)
        a = ap.parse_args()
        verify(Path(a.out), Path(a.verify))
        return
    run.argparse = types.SimpleNamespace(ArgumentParser=Parser)
    run.make_seat, run.play_trip, run.play_cell = traced_seat, traced_trip, traced_cell
    run.main()


if __name__ == "__main__":
    main()
