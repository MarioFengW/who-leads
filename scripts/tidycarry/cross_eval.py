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

A robot may also be NAME=mirror:MODEL.zip (the model run through the left-right mirror,
mirror.py: same skill, every left/right habit flipped) or NAME=script:STYLE (a scripted partner,
partners.py; its personality is drawn per trip from a fixed seed, so every pair meets the same
draws). Pairs of two scripted partners are skipped, and with --focus A,B only pairs that seat A
or B are played (the other robots are partners, not under test). Each pair row says how the two robots are
related (lineage.py): "same root", "met" (one practised with the other's root), "strangers",
"scripted" or "unresolved" (a lineage that cannot be traced); only "strangers" rows measure
never-met partners.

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
from lineage import lineage, pair_relation  # noqa: E402
from train_ppo import (  # noqa: E402
    OUTCOMES,
    _obs,
    eval_scenes,
    make_reader,
    run_params,
    task_of,
)

from who_leads.envs.tidycarry.env import TidyCarryEnv  # noqa: E402
from who_leads.envs.tidycarry.mirror import mirror_action, mirror_obs  # noqa: E402
from who_leads.envs.tidycarry.partners import Scripted  # noqa: E402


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


class ModelSeat:
    """A trained robot in one seat, with its own Reader memory, optionally through the mirror."""

    def __init__(self, path: str, mirrored: bool):
        self.model, self.norm, self.cfg = load(path)
        self.mirrored = mirrored
        self.reader = make_reader(self.cfg)

    def reset(self, env, seat: int, rng) -> None:
        self.seat = seat
        if self.reader:
            self.reader.reset()

    def view(self, x: np.ndarray) -> np.ndarray:
        return mirror_obs(x) if self.mirrored else x

    def act(self, env, o: np.ndarray) -> np.ndarray:
        v = self.view(o)
        v = self.reader.obs(v) if self.reader else v
        a, _ = self.model.predict(self.norm.normalize_obs(v[self.seat:self.seat + 1]),
                                  deterministic=True)
        return mirror_action(a[0]) if self.mirrored else a[0]

    def push(self, env_obs: np.ndarray, act: np.ndarray) -> None:
        if self.reader:  # memory in the robot's own (possibly mirrored) frame
            self.reader.push(self.view(env_obs), mirror_action(act) if self.mirrored else act)


class ScriptSeat:
    def __init__(self, style: str):
        self.partner = Scripted(style)

    def reset(self, env, seat: int, rng) -> None:
        self.partner.reset(env, seat, rng)

    def act(self, env, o: np.ndarray) -> np.ndarray:
        return self.partner.act(env)

    def push(self, env_obs: np.ndarray, act: np.ndarray) -> None:
        pass


def make_seat(spec: str):
    if spec.startswith("script:"):
        return ScriptSeat(spec.split(":", 1)[1])
    if spec.startswith("mirror:"):
        return ModelSeat(spec.split(":", 1)[1], mirrored=True)
    return ModelSeat(spec, mirrored=False)


def model_path(spec: str) -> str | None:
    if spec.startswith("script:"):
        return None
    return spec.split(":", 1)[1] if spec.startswith("mirror:") else spec


def play(job) -> list[dict]:
    import torch

    torch.set_num_threads(1)
    (na, pa), (nb, pb), kind, n, rules, scene_set = job
    seats = [make_seat(pa), make_seat(pb)]
    cfgs = [x.cfg for x in seats if isinstance(x, ModelSeat)]
    if rules == "train" and len({c["twist_mode"] for c in cfgs}) > 1:
        raise SystemExit(f"{na} and {nb} trained with different wrists; use --rules spec")
    params = run_params(cfgs[0], rules)  # "spec": the fixed v3 robot; "train": a model's rules
    env = TidyCarryEnv(task_of(kind), params, record=True)
    rng = np.random.default_rng(1234)  # scripted personalities: the same draws for every pair
    rows = []
    for i, sc in enumerate(eval_scenes(kind, n, params, scenes=scene_set)):
        obs, info = env.reset(scene=sc)
        for j, x in enumerate(seats):
            x.reset(env, j, rng)
        events = []
        while True:
            o = _obs(env, obs)
            act = np.stack([x.act(env, o) for x in seats]).astype(np.float32)
            obs, _, term, trunc, info = env.step(act)
            for x in seats:
                x.push(obs, np.clip(act, -1.0, 1.0))
            events += info["events"]
            if term or trunc:
                break
        partner = {f"seat{j}": x.partner.info for j, x in enumerate(seats)
                   if isinstance(x, ScriptSeat)}
        rows.append({"a": na, "b": nb, "kind": kind, "i": i, **partner,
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
    ap.add_argument("--focus", default=None,
                    help="comma list of NAMEs under test: only pairs with at least one of them "
                         "in a seat are played (default: every pair)")
    a = ap.parse_args()
    models = [tuple(m.split("=", 1)) for m in a.models]
    if all(spec.startswith("script:") for _, spec in models):
        raise SystemExit("at least one trained model is needed")
    focus = None if a.focus is None else {f for f in a.focus.split(",") if f}
    if focus is not None and not focus:
        raise SystemExit(f"--focus {a.focus!r} names no robot (omit it to play every pair)")
    if focus and focus - {n for n, _ in models}:
        raise SystemExit(f"--focus names not among the models: {sorted(focus - {n for n, _ in models})}")
    trace = {name: (lineage(model_path(spec)) if model_path(spec) else None)
             for name, spec in models}
    skipped = {(x, y) for (x, sx), (y, sy) in itertools.product(models, models)
                     if (sx.startswith("script:") and sy.startswith("script:"))
                     or (focus and x not in focus and y not in focus)}
    jobs = [(x, y, a.kind, a.n, a.rules, a.scenes) for x, y in itertools.product(models, models)
            if (x[0], y[0]) not in skipped]
    with mp.get_context("fork").Pool(a.jobs) as pool:
        trips = [r for rows in pool.map(play, jobs) for r in rows]
    pairs = []
    for (na, _), (nb, _) in itertools.product(models, models):
        if (na, nb) in skipped:
            continue
        rs = [r for r in trips if r["a"] == na and r["b"] == nb]
        ok = [r["time"] for r in rs if r["outcome"] == "success"]
        pairs.append({"a": na, "b": nb, "kind": a.kind, "n": len(rs),
                      "relation": pair_relation(trace[na], trace[nb]),
                      **{o: sum(r["outcome"] == o for r in rs) for o in OUTCOMES},
                      "mean_touch_count": round(sum(r["touch_count"] for r in rs) / len(rs), 3),
                      "mean_contact_time": round(sum(r["contact_time"] for r in rs) / len(rs), 3),
                      "mean_success_time": round(sum(ok) / len(ok), 2) if ok else None,
                      "scenarios": dict(Counter(r["scenario"] for r in rs))})
    meta = {"rules": a.rules, "scenes": a.scenes, "n": a.n,
            "benchmark": a.rules == "spec" and a.scenes == "spec" and a.n >= 128
            and a.kind in ("T1", "T4", "T8")}
    meta["lineage"] = trace
    Path(a.out).write_text(json.dumps({"meta": meta, "pairs": pairs, "trips": trips}))
    names = [m[0] for m in models]
    print("seat0 \\ seat1  " + "  ".join(f"{x:>10s}" for x in names))
    cell = {(p["a"], p["b"]): p for p in pairs}
    for na in names:
        print(f"{na:>13s}  " + "  ".join(
            f"{cell[(na, nb)]['success'] if (na, nb) in cell else '-':>10}" for nb in names))
    for rel in ("same root", "met", "strangers", "scripted", "unresolved"):
        rows = [p for p in pairs if p["relation"] == rel and p["a"] != p["b"]]
        if rows:
            ok, n = sum(p["success"] for p in rows), sum(p["n"] for p in rows)
            print(f"{rel:>10s}: {ok}/{n} = {ok / n:.1%} over {len(rows)} ordered pairs")


if __name__ == "__main__":
    main()
