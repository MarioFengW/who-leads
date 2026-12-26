"""The rolecarry exam for any policy: does it lead, does it follow, and does it change role?

uv run --extra rolecarry python docs/poster_context/rolecarry/exam.py \\
    --agent ours=docs/poster_context/rolecarry/models/P5H_s79.pt \\
    --agent theirs=my_package.my_module:make_agent --key 1 --workers 8 --out exam_out

An agent is one of
  - a path to a rolecarry model (.pt);
  - geo (always leads), comply (always follows), stubborn (leads, gives way a little),
    role_oracle (a script that is told the partner's role);
  - package.module:factory, where factory() returns an object with reset(scene) and
    act(view) -> (vx, vy, turn) in [-1, 1]; view is who_leads.envs.tidycarry.obs.robot_view.
It plays both ends of the bar against our scripted partners. Rows, scenes, switch points and
partner draws are those of the final test and are the same for every agent of one call.
The partners read the route map; the agent under test does not get it.
"""

from __future__ import annotations

import argparse
import importlib
import json
import multiprocessing as mp
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from who_leads.envs.tidycarry import scene

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "results/rolecarry/diag/V4_eval"))
sys.path.insert(0, str(REPO / "results/rolecarry/diag/V3_scorecard"))
ROWS = {  # row name in the code: what the partner does
    "follower": "passive the whole way",
    "leader>follower": "leads, then goes passive",
    "detour_strong": "leads, insists on the longer way",
    "follower>leader": "passive, then insists on the longer way",
    "F>L>F": "passive, insists on the longer way, passive again",
    "L>F>L": "insists on the longer way, passive, insists again",
}
USED = {1: "development rooms", 2: "spent", 3: "spent", 4: "spent: our final test"}


class Scenes:
    """The same scenes as `test_scenes`, each made only when it is asked for (0.3-1 s each)."""

    def __init__(self, task: str, n: int = 128, key: int = 0):
        self.task, self.n, self.base = task, n, scene.TEST_SEED_BASE + key * 100_000

    def __getitem__(self, i: int):
        if not 0 <= i < self.n:
            raise IndexError(i)
        return scene.scene_from_seed(self.task, self.base + i, None, "eval")


def init() -> None:
    import v4

    v4.init()
    scene.test_scenes = Scenes
    v3 = v4._S["v3"]
    known = v3._subject

    def subject(name: str, spec: str):
        if ":" in spec and not Path(spec).exists():
            if name not in v3._S:
                module, factory = spec.split(":", 1)
                v3._S[name] = getattr(importlib.import_module(module), factory)()
            return v3._S[name]
        return known(name, spec)

    v3._subject = subject


def job(j: dict) -> dict:
    import v4

    return v4.do_job(j)


def share(episodes: list[dict], test) -> float:
    return round(sum(bool(test(e)) for e in episodes) / len(episodes), 3)


def scores(episodes: list[dict]) -> dict:
    row = {r: [e for e in episodes if e["row"] == r] for r in ROWS}
    row = {r: x for r, x in row.items() if x}
    won = {r: share(x, lambda e: e["success"]) for r, x in row.items()}
    out = {"episodes": len(episodes), "success by row": won}
    if {"follower", "leader>follower"} <= set(won):
        out["leads"] = round((won["follower"] + won["leader>follower"]) / 2, 3)
    if "detour_strong" in row:  # every obstacle passed on the partner's side, whatever came after
        out["follows"] = share(
            row["detour_strong"],
            lambda e: all(e["sides"][int(k)] == side for k, side in e["forced"].items()),
        )
    if "leads" in out and "follows" in out:
        out["weaker of the two"] = min(out["leads"], out["follows"])
    if "F>L>F" in won:
        out["leader changes twice"] = won["F>L>F"]
    out["bar torn loose, no contact"] = share(episodes, lambda e: e["clean_drop"])
    out["collision"] = share(episodes, lambda e: e["outcome"] == "collision")
    out["timeout"] = share(episodes, lambda e: e["outcome"] == "timeout")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--agent", action="append", required=True, metavar="NAME=SPEC")
    ap.add_argument("--rows", nargs="+", default=list(ROWS), choices=list(ROWS))
    ap.add_argument("--key", type=int, default=1, help="scene key; 0 is refused (sealed)")
    ap.add_argument("--n", type=int, default=16, help="scenes per task (T1, T4, T8), both ends")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", required=True, help="new folder for episodes.jsonl and scores.json")
    a = ap.parse_args()
    if a.key == 0:
        raise SystemExit("key 0 is the team's sealed test set")
    if a.key in USED:
        print(f"note: key {a.key} has been used by rolecarry ({USED[a.key]})")
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[v] = "1"
    import v4

    agents = dict(x.split("=", 1) for x in a.agent)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=False)
    v4.HERE, v4.is_ref, v4.ckpt = out, lambda name: False, agents.__getitem__
    scene.test_scenes = Scenes
    t0 = time.time()
    jobs = v4.v3_jobs(a.rows, list(agents), a.key, n=a.n)
    jobs.sort(key=lambda j: (j["task"], j["i"]))  # neighbours share a scene's route map
    print(f"{len(jobs)} carries, scenes picked in {time.time() - t0:.0f} s", flush=True)
    context = mp.get_context("spawn")
    with ProcessPoolExecutor(a.workers, mp_context=context, initializer=init) as pool:
        episodes = list(pool.map(job, jobs, chunksize=4))
    text = "".join(json.dumps(e, default=float) + "\n" for e in episodes)
    (out / "episodes.jsonl").write_text(text)
    result = {n: scores([e for e in episodes if e["name"] == n]) for n in agents}
    (out / "scores.json").write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1))
    print(f"{time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
