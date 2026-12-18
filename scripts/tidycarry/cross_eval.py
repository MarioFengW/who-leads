"""Pairing test, and the spec v3 evaluation (spec section 6): pair robots from different runs
(each seat runs its own network and normalizer) on fixed held-out scenes, every ordered pair (so
both seat orders for different partners, self-pairs included), and classify every trip like
analyze_run.py.

Spec evaluation = the defaults: --rules spec (the fixed v3 robot and rules), --scenes spec (the
eval-layout test set), --n 128 per task and seat order; run it once per task (--kind T1 / T4 / T8).
Each pair reports success, detach, collision, drop, timeout, mean touch count, mean contact time
and mean time of successful trips. Smaller --n, --rules train or --scenes historical are for
debugging and rerunning pre-v3 results, not benchmark numbers.

    python scripts/tidycarry/cross_eval.py OUT.json --kind T1 NAME=MODEL.zip NAME2=MODEL2.zip ...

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
from train_ppo import OUTCOMES, Reader, _obs, eval_scenes, run_params, task_of  # noqa: E402

from who_leads.envs.tidycarry.env import TidyCarryEnv  # noqa: E402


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
    (na, pa), (nb, pb), kind, n, rules, scene_set = job
    ma, va, cfa = load(pa)
    mb, vb, cfb = load(pb)
    if rules == "train" and cfa["twist_mode"] != cfb["twist_mode"]:
        raise SystemExit(f"{na} and {nb} trained with different wrists; use --rules spec")
    params = run_params(cfa, rules)  # "spec": the fixed v3 robot; "train": seat 0's rules
    env = TidyCarryEnv(task_of(kind), params, record=True)
    rows = []
    mems = [Reader(c["reader"]) if c.get("reader") else None for c in (cfa, cfb)]  # per model
    for i, sc in enumerate(eval_scenes(kind, n, params, scenes=scene_set)):
        obs, info = env.reset(scene=sc)
        for m in mems:
            if m:
                m.reset()
        events = []
        while True:
            o = _obs(env, obs)
            oa = mems[0].obs(o) if mems[0] else o
            ob = mems[1].obs(o) if mems[1] else o
            act_a, _ = ma.predict(va.normalize_obs(oa[:1]), deterministic=True)
            act_b, _ = mb.predict(vb.normalize_obs(ob[1:]), deterministic=True)
            act = np.concatenate((act_a, act_b))
            obs, _, term, trunc, info = env.step(act)
            for m in mems:
                if m:
                    m.push(obs, np.clip(act, -1.0, 1.0))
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
    ap.add_argument("--kind", default="T1", help="T1 / T4 / T8 (spec tasks), or a training kind")
    ap.add_argument("--n", type=int, default=128, help="trips per ordered pair (spec: >= 128)")
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--rules", default="spec", choices=("spec", "train"),
                    help="spec: the fixed v3 robot and rules; train: seat 0's training rules")
    ap.add_argument("--scenes", default="spec", choices=("spec", "historical"),
                    help="spec: eval-layout test scenes; historical: the pre-v3 test set")
    a = ap.parse_args()
    models = [tuple(m.split("=", 1)) for m in a.models]
    jobs = [(x, y, a.kind, a.n, a.rules, a.scenes) for x, y in itertools.product(models, models)]
    with mp.get_context("fork").Pool(a.jobs) as pool:
        trips = [r for rows in pool.map(play, jobs) for r in rows]
    pairs = []
    for (na, _), (nb, _) in itertools.product(models, models):
        rs = [r for r in trips if r["a"] == na and r["b"] == nb]
        ok = [r["time"] for r in rs if r["outcome"] == "success"]
        pairs.append({"a": na, "b": nb, "kind": a.kind, "n": len(rs),
                      **{o: sum(r["outcome"] == o for r in rs) for o in OUTCOMES},
                      "mean_touch_count": round(sum(r["touch_count"] for r in rs) / len(rs), 3),
                      "mean_contact_time": round(sum(r["contact_time"] for r in rs) / len(rs), 3),
                      "mean_success_time": round(sum(ok) / len(ok), 2) if ok else None,
                      "scenarios": dict(Counter(r["scenario"] for r in rs))})
    meta = {"rules": a.rules, "scenes": a.scenes, "n": a.n,
            "benchmark": a.rules == "spec" and a.scenes == "spec" and a.n >= 128
            and a.kind in ("T1", "T4", "T8")}
    Path(a.out).write_text(json.dumps({"meta": meta, "pairs": pairs, "trips": trips}))
    names = [m[0] for m in models]
    print("seat0 \\ seat1  " + "  ".join(f"{x:>10s}" for x in names))
    for na in names:
        print(f"{na:>13s}  " + "  ".join(
            f"{next(p['success'] for p in pairs if p['a'] == na and p['b'] == nb):>10d}"
            for nb in names))


if __name__ == "__main__":
    main()
