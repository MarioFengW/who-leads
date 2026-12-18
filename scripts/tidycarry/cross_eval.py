"""Stranger test: pair robots from different runs (each seat runs its own network and normalizer)
on fixed held-out scenes, both seat orders, and classify every trip like analyze_run.py.

    python scripts/tidycarry/cross_eval.py OUT.json --kind empty-long --n 64 \
        NAME=MODEL.zip NAME2=MODEL2.zip ...

MODEL may be a run's model.zip (uses vecnormalize.pkl next to it) or checkpoints/model_<N>_steps.zip
(uses the matching vecnormalize). Every ordered pair (A in seat 0, B in seat 1), self-pairs
included, is played on the same n scenes. Pass --jobs to run pairs in parallel processes.
OUT.json: {"pairs": [{"a", "b", "kind", "n", "success", "scenarios": {...}}], "trips": [...]}.
"""

from __future__ import annotations

import argparse
import itertools
import json
import multiprocessing as mp
import pickle
import sys
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "src"))

from analyze_run import describe  # noqa: E402
from train_ppo import _obs, eval_scenes, run_params  # noqa: E402
from who_leads.envs.tidycarry.env import TidyCarryEnv  # noqa: E402
from who_leads.envs.tidycarry.scene import TASKS  # noqa: E402


def load(path: str):
    from stable_baselines3 import PPO

    p = Path(path)
    vn = p.with_name(p.name.replace("model_", "vecnormalize_")).with_suffix(".pkl") \
        if p.name.startswith("model_") else p.with_name("vecnormalize.pkl")
    with open(vn, "rb") as f:
        norm = pickle.load(f)
    norm.training = False
    cfg = json.loads((p.parent if p.name == "model.zip" else p.parent.parent)
                     .joinpath("cmd.txt").read_text().split("\n", 1)[1])
    return PPO.load(str(p), device="cpu"), norm, cfg


def play(job) -> list[dict]:
    import torch

    torch.set_num_threads(1)
    (na, pa), (nb, pb), kind, n, rules = job
    ma, va, cfa = load(pa)
    mb, vb, cfb = load(pb)
    if cfa["twist_mode"] != cfb["twist_mode"]:
        raise SystemExit(f"{na} and {nb} use different wrists")
    params = run_params(cfa, rules)  # "train": seat 0's training rules
    env = TidyCarryEnv(kind if kind in TASKS else "T1", params, record=True)
    rows = []
    for i, sc in enumerate(eval_scenes(kind, n, params)):
        obs, info = env.reset(scene=sc)
        events = []
        while True:
            o = _obs(env, obs)
            act_a, _ = ma.predict(va.normalize_obs(o[:1]), deterministic=True)
            act_b, _ = mb.predict(vb.normalize_obs(o[1:]), deterministic=True)
            obs, _, term, trunc, info = env.step(np.concatenate((act_a, act_b)))
            events += info["events"]
            if term or trunc:
                break
        rows.append({"a": na, "b": nb, "kind": kind, "i": i,
                     **describe(env, info, env.frames, events)})
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("models", nargs="+", help="NAME=PATH")
    ap.add_argument("--kind", default="empty-long")
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--rules", default="spec", choices=("spec", "train"),
                    help="spec: the spec v3 evaluation rules; train: seat 0's training rules")
    a = ap.parse_args()
    models = [tuple(m.split("=", 1)) for m in a.models]
    jobs = [(x, y, a.kind, a.n, a.rules) for x, y in itertools.product(models, models)]
    with mp.get_context("fork").Pool(a.jobs) as pool:
        trips = [r for rows in pool.map(play, jobs) for r in rows]
    pairs = []
    for (na, _), (nb, _) in itertools.product(models, models):
        rs = [r for r in trips if r["a"] == na and r["b"] == nb]
        pairs.append({"a": na, "b": nb, "kind": a.kind, "n": len(rs),
                      "success": sum(r["outcome"] == "success" for r in rs),
                      "scenarios": dict(Counter(r["scenario"] for r in rs))})
    Path(a.out).write_text(json.dumps({"pairs": pairs, "trips": trips}))
    names = [m[0] for m in models]
    print("seat0 \\ seat1  " + "  ".join(f"{x:>10s}" for x in names))
    for na in names:
        print(f"{na:>13s}  " + "  ".join(
            f"{next(p['success'] for p in pairs if p['a'] == na and p['b'] == nb):>10d}"
            for nb in names))


if __name__ == "__main__":
    main()
