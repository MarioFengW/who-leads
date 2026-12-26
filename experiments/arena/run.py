"""Play the arena: every policy under test with every partner, both ends, on the same scenes.

    python experiments/arena/run.py CONFIG.toml --out DIR [--models-root DIR] [--workers N]
        [--only X | X::Y] [--dry-run | --list-files]

One file per task and pair: DIR/T1__A__B.jsonl, written as .part and renamed when complete, so a
rerun of the same command skips finished pairs and replays the interrupted ones. See README.md.
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"  # before numpy: one thread per worker

import argparse  # noqa: E402
import functools  # noqa: E402
import json  # noqa: E402
import multiprocessing as mp  # noqa: E402
import platform  # noqa: E402
import time  # noqa: E402
from collections import Counter  # noqa: E402
from concurrent.futures import ProcessPoolExecutor, as_completed  # noqa: E402
from datetime import datetime  # noqa: E402
from pathlib import Path  # noqa: E402

import gymnasium  # noqa: E402
import mujoco  # noqa: E402
import numpy as np  # noqa: E402
import plan  # noqa: E402
import scipy  # noqa: E402
import stable_baselines3  # noqa: E402
import torch  # noqa: E402
from agents import Trip, cross_eval, make_seat  # noqa: E402

from who_leads.envs.tidycarry.env import TidyCarryEnv  # noqa: E402

MUJOCO = "4.1.0"
BAR_HZ = 5
PARAMS = cross_eval.run_params({}, "spec")  # the spec's fixed robot and evaluation rules


def play_trip(env, seats, trip: Trip) -> dict:
    """One trip; the same loop as cross_eval.play and smoke_test.play."""
    obs, _ = env.reset(scene=trip.scenes[trip.i])
    for end, seat in enumerate(seats):
        seat.reset(env, end, trip)
    every = round(1 / (BAR_HZ * env.params.decision_dt))
    bar, decisions, done = [env.raw_state()["bar_pos"][:2]], 0, False
    while not done:
        seen = cross_eval.policy_obs(env, obs, None)
        # not cast to float32 as in cross_eval.play: Lucas's agents return float32 anyway, and
        # Ryan's own loops keep his scripts' float64 (a cast changes some of his trips)
        actions = np.stack([seat.act(env, seen) for seat in seats])
        obs, _, terminated, truncated, info = env.step(actions)
        for seat in seats:
            seat.push(obs, np.clip(actions, -1.0, 1.0))
        decisions, done = decisions + 1, terminated or truncated
        if decisions % every == 0 or done:
            bar.append(info["bar_pos"][:2].copy())
    return {
        "i": trip.i,
        "seed": env.scene.seed,
        "outcome": info["outcome"],
        "time": round(float(info["time"]), 3),
        "decisions": decisions,
        "touch_count": int(info["touch_count"]),
        "contact_time": round(float(info["contact_time"]), 3),
        "end_event": info["events"][-1],  # e.g. collision:obstacle_0/robot1
        "bar_xy": [[round(float(x), 3), round(float(y), 3)] for x, y in bar],
    }


@functools.lru_cache(maxsize=3)
def scenes_of(task: str, n: int, key: int) -> list:
    return cross_eval.eval_scenes(task, n, PARAMS, key, "spec")


def play_cell(cfg: dict, cell: plan.Cell, out: Path, header: dict) -> str:
    """Play one cell and write its file; returns a line for the log."""
    plan.check_scenes(cfg["scenes_per_task"])
    t0, cpu0, outcomes = time.time(), time.process_time(), Counter()
    torch.set_num_threads(1)
    plan.check_key(header["key"], cfg["key"])
    entries = [cfg["entries"][cell.a], cfg["entries"][cell.b]]
    first, second = (make_seat(cfg, e) for e in entries)  # checks the model files again
    scenes = scenes_of(cell.task, cfg["scenes_per_task"], header["key"])
    env = TidyCarryEnv(cell.task, PARAMS)
    part = out / f"{cell.name}.part"
    with open(part, "w") as f:
        f.write(json.dumps(header) + "\n")
        for ends in cell.orders:
            seats = [first, second] if ends == (cell.a, cell.b) else [second, first]
            # as cross_eval.play: one stream per seat order, so a Lucas script has the same
            # personality in scene i whoever its partner is and whichever end it holds
            rng = np.random.default_rng(1234)
            for i in range(len(scenes)):
                if (parent := mp.parent_process()) and not parent.is_alive():
                    os._exit(1)  # the runner was killed: do not go on writing behind its back
                trip = play_trip(env, seats, Trip(header["key"], scenes, i, rng))
                f.write(json.dumps({"task": cell.task, "ends": ends, **trip}) + "\n")
                f.flush()
                outcomes[trip["outcome"]] += 1
    part.replace(out / f"{cell.name}.jsonl")
    cpu, wall = time.process_time() - cpu0, time.time() - t0
    return f"{cell.name}: {dict(outcomes)}, {cpu:.1f} CPU s, {wall:.1f} s"


def manifest_of(cfg: dict) -> dict:
    """Everything the results depend on. Checks and hashes the files of every model."""
    models = [e for e in cfg["entries"].values() if e["kind"] in plan.MODELS]
    packages = (mujoco, torch, stable_baselines3, np, gymnasium, scipy)
    return {
        **plan.identity(cfg),
        "versions": {
            "python": platform.python_version(),
            **{m.__name__: m.__version__ for m in packages},
        },
        "files": {e["id"]: plan.check_files(cfg, e) for e in models},
    }


def play_and_log(cfg: dict, todo: list[plan.Cell], out: Path, manifest: dict, workers: int) -> None:
    date = {"date": datetime.now().astimezone().isoformat(timespec="seconds")}
    jobs = [(cfg, c, out, plan.header_of(cfg, c, manifest) | date) for c in todo]
    if workers == 0:
        for k, job in enumerate(jobs, 1):
            print(f"[{k}/{len(jobs)}] {play_cell(*job)}", flush=True)
        return
    failed = []
    with ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn")) as pool:
        names = {pool.submit(play_cell, *job): job[1].name for job in jobs}
        for k, done in enumerate(as_completed(names), 1):
            error = done.exception()
            if error:
                failed.append(names[done])
            line = f"{names[done]}: FAILED {error!r}" if error else done.result()
            print(f"[{k}/{len(jobs)}] {line}", flush=True)
    if failed:
        raise SystemExit(f"{len(failed)} cells FAILED; rerun the same command: {failed}")


def print_plan(cfg: dict, todo: list[plan.Cell], finished: set[plan.Cell]) -> None:
    rows: dict[tuple[str, str], list[int]] = {}
    for c in todo:
        groups = [cfg["entries"][e]["group"] for e in (c.a, c.b)]
        row = rows.setdefault(tuple(groups), [0, 0, 0])
        n = len(c.orders) * cfg["scenes_per_task"]
        row[0], row[1], row[2] = row[0] + 1, row[1] + n, row[2] + n * (c in finished)
    print(f"key {cfg['key']}, {'/'.join(cfg['tasks'])}, {cfg['scenes_per_task']} scenes per task")
    print(f"{'pairs x tasks':>13s} {'trips':>8s} {'finished':>8s}  groups, in playing order")
    for groups, row in rows.items():
        print(f"{row[0]:13d} {row[1]:8d} {row[2]:8d}  {' + '.join(groups)}")
    cell_n, trips, done = map(sum, zip(*rows.values(), strict=True))
    print(f"{cell_n:13d} {trips:8d} {done:8d}  total", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--out", required=True, help="folder of the result files (made if missing)")
    ap.add_argument("--models-root", help="folder of Lucas's models (default: the config's)")
    ap.add_argument("--key", type=int, help="optional: must be the config's key")
    ap.add_argument("--workers", type=int, default=0, help="0: play in this process")
    ap.add_argument("--only", action="append", default=[], help="id or group, or X::Y; repeatable")
    ap.add_argument("--dry-run", action="store_true", help="print the plan, play nothing")
    ap.add_argument("--list-files", action="store_true", help="print the files models_root needs")
    a = ap.parse_args()
    if mujoco.__version__ != MUJOCO:
        plan.refuse(f"MuJoCo is {mujoco.__version__}, the arena needs {MUJOCO} (see README.md)")
    cfg, out = plan.load_config(a.config, a.models_root), Path(a.out)
    plan.check_key(cfg["key"] if a.key is None else a.key, cfg["key"])
    cells = plan.cells(cfg, a.only)
    if not cells:
        plan.refuse("no cell matches --only")
    used = [cfg["entries"][e] for e in dict.fromkeys(e for c in cells for e in (c.a, c.b))]
    if a.list_files:
        for e in used:
            for f in plan.model_files(cfg, e) if e["kind"] == "lucas_model" else []:
                print(f.relative_to(plan.root_of(cfg, e)))
        return
    if a.dry_run and not (out / "manifest.json").exists():
        print_plan(cfg, cells, set())  # needs no model files
        return
    expected = manifest_of(cfg)
    manifest, finished = plan.read_manifest(out, expected), set()
    for c in cells if manifest else []:
        try:
            plan.read_cell(cfg, c, out, manifest)
            finished.add(c)
        except plan.Partial:
            pass
    print_plan(cfg, cells, finished)
    if a.dry_run:
        return
    for e in used:
        make_seat(cfg, e)  # a wrong script name fails here, not hours later
    if manifest is None:
        manifest = expected
        out.mkdir(parents=True, exist_ok=True)
        (out / "manifest.tmp").write_text(json.dumps(manifest, indent=1) + "\n")
        (out / "manifest.tmp").replace(out / "manifest.json")
    play_and_log(cfg, [c for c in cells if c not in finished], out, manifest, a.workers)


if __name__ == "__main__":
    main()
