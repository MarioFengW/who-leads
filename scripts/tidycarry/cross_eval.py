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
or B are played (the other robots are partners, not under test). --scripted-pairs (off by default)
plays a pair of two scripted partners when --focus names one of them; it is how the scripted
ceiling (script:firm with script:easy) is measured, with independent personalities: seat 0 draws
from the standard stream, seat 1 from a separate one (only when both seats are scripted; a model +
scripted pair draws from the standard stream in either seat). It takes --rules spec only. Each pair
row says how the two robots are related (lineage.py): "same root", "met" (one practised with the other's root), "strangers",
"scripted" or "unresolved" (a lineage that cannot be traced); only "strangers" rows measure
never-met partners.

MODEL may be a run's model.zip (uses vecnormalize.pkl next to it) or checkpoints/model_<N>_steps.zip
(uses the matching vecnormalize). Every ordered pair (A in seat 0, B in seat 1), self-pairs
included, is played on the same n scenes. Pass --jobs to run pairs in parallel processes.
OUT.json: {"pairs": [{"a", "b", "kind", "n", "success", "scenarios": {...}, "phases": {...}}],
"trips": [...], "key", "scene_set"}.

--key K picks the scene set (default EVAL_KEY, the test scenes; SELECT_KEY = the picking scenes,
for every decision before the final test). OUT.json names it at top level: "key" and "scene_set"
("test", "picking" or "other"), and the printed summary says it too. --scenes historical reruns
pre-v3 results, which all used the test scenes, so it takes no other key. Keys are >= 0 and --n at
most 100000 (check_key), so no scene comes from the training seeds or from another key's set.
meta.benchmark is true only on the test key, and never with --scripted-pairs (an experimental
mode for the ceilings, not the spec test).

Every failed trip gets its phase (analyze_run.phase, AUDIT-SPEC section 3): "launch" (grip loss or
collision in the first 4 s), "pass" (never entered the goal circle), "settle" (entered it but
failed); successes get null. Each pair counts them in "phases".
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

from analyze_run import PHASES, describe, phase  # noqa: E402
from lineage import lineage, pair_relation  # noqa: E402
from train_ppo import (  # noqa: E402
    EVAL_KEY,
    OUTCOMES,
    SELECT_KEY,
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


def scene_label(key: int) -> str:
    """Plain name of a scene key, so picking-scene results are never read as test results."""
    return {EVAL_KEY: "test", SELECT_KEY: "picking"}.get(key, "other")


def run_meta(a, trace: dict) -> dict:
    """OUT.json "meta". benchmark is true only for the spec test: spec rules, spec scenes, the test
    key (EVAL_KEY), n >= 128, a spec task and no --scripted-pairs; picking-scene results and
    scripted-pair runs are never benchmark numbers."""
    return {"rules": a.rules, "scenes": a.scenes, "n": a.n,
            "benchmark": a.rules == "spec" and a.scenes == "spec" and a.key == EVAL_KEY
            and a.n >= 128 and a.kind in ("T1", "T4", "T8") and not a.scripted_pairs,
            "lineage": trace}


def check_key(a) -> None:
    """Refuse scene sets that leave the test-seed range or overlap another key's scenes. Scene i of
    key K uses seed TEST_SEED_BASE + K * 100_000 + i: a negative key reaches below TEST_SEED_BASE,
    the seeds training draws from, and n > 100_000 runs into key K + 1 (EVAL_KEY into SELECT_KEY).
    Seeds above TEST_SEED_BASE hold no other reserved range, so a large key is allowed."""
    if a.key < 0:
        raise SystemExit(f"--key {a.key}: keys must be >= 0 (a negative key reaches the seeds "
                         "below TEST_SEED_BASE that training scenes use)")
    if a.n > 100_000:
        raise SystemExit(f"--n {a.n}: at most 100000 trips per pair (more would use the scenes "
                         "of the next key)")
    if a.scenes == "historical" and a.key != EVAL_KEY:
        raise SystemExit("--scenes historical reruns pre-v3 results on the test scenes; "
                         f"it takes no --key other than {EVAL_KEY}")


def play(job) -> list[dict]:
    import torch

    torch.set_num_threads(1)
    (na, pa), (nb, pb), kind, n, rules, scene_set, key = job
    seats = [make_seat(pa), make_seat(pb)]
    cfgs = [x.cfg for x in seats if isinstance(x, ModelSeat)]
    if rules == "train" and not cfgs:
        raise SystemExit(f"{na} and {nb} are both scripted: --rules train needs a model's rules")
    if rules == "train" and len({c["twist_mode"] for c in cfgs}) > 1:
        raise SystemExit(f"{na} and {nb} trained with different wrists; use --rules spec")
    # "spec": the fixed v3 robot (no model needed); "train": a model's rules
    params = run_params(cfgs[0] if cfgs else {}, rules)
    env = TidyCarryEnv(task_of(kind), params, record=True)
    # scripted personalities: the same draws for every pair (the standard stream); when both seats
    # are scripted, seat 1 draws from a separate stream so the two personalities are independent
    standard = np.random.default_rng(1234)
    rngs = [standard, np.random.default_rng([1234, 1]) if not cfgs else standard]
    rows = []
    for i, sc in enumerate(eval_scenes(kind, n, params, key, scene_set)):
        obs, info = env.reset(scene=sc)
        for j, x in enumerate(seats):
            x.reset(env, j, rngs[j])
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
        row = {"a": na, "b": nb, "kind": kind, "i": i, **partner,
               **describe(env, info, env.frames, events)}
        row["phase"] = phase(row)
        rows.append(row)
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
    ap.add_argument("--scripted-pairs", action="store_true",
                    help="also play a pair of two scripted partners when --focus names one of "
                         "them (the scripted ceiling); --rules spec only")
    ap.add_argument("--key", type=int, default=EVAL_KEY,
                    help=f"scene set: {EVAL_KEY} (EVAL_KEY) = test, {SELECT_KEY} (SELECT_KEY) = "
                         "picking scenes for decisions before the final test")
    a = ap.parse_args()
    check_key(a)
    models = [tuple(m.split("=", 1)) for m in a.models]
    if all(spec.startswith("script:") for _, spec in models) and not a.scripted_pairs:
        raise SystemExit("at least one trained model is needed")
    focus = None if a.focus is None else {f for f in a.focus.split(",") if f}
    if focus is not None and not focus:
        raise SystemExit(f"--focus {a.focus!r} names no robot (omit it to play every pair)")
    if focus and focus - {n for n, _ in models}:
        raise SystemExit(f"--focus names not among the models: {sorted(focus - {n for n, _ in models})}")
    scripted = {n for n, spec in models if spec.startswith("script:")}
    if a.scripted_pairs and a.rules != "spec":
        raise SystemExit("--scripted-pairs takes --rules spec only (a pair of two scripted "
                         "partners has no model's rules)")
    if a.scripted_pairs and not (focus and focus & scripted):
        raise SystemExit("--scripted-pairs needs --focus naming a scripted partner")
    trace = {name: (lineage(model_path(spec)) if model_path(spec) else None)
             for name, spec in models}
    skipped = {(x, y) for (x, sx), (y, sy) in itertools.product(models, models)
                     if (sx.startswith("script:") and sy.startswith("script:")
                         and not (a.scripted_pairs and focus & {x, y}))
                     or (focus and x not in focus and y not in focus)}
    jobs = [(x, y, a.kind, a.n, a.rules, a.scenes, a.key)
            for x, y in itertools.product(models, models) if (x[0], y[0]) not in skipped]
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
                      "scenarios": dict(Counter(r["scenario"] for r in rs)),
                      "phases": {ph: sum(r["phase"] == ph for r in rs) for ph in PHASES}})
    meta = run_meta(a, trace)
    if a.scripted_pairs:  # only then, so OUT.json without the flag is as it was
        meta["scripted_pairs"] = True
        meta["scripted_pair_seat1_stream"] = "default_rng([1234, 1])"
    label = scene_label(a.key)
    Path(a.out).write_text(json.dumps({"meta": meta, "pairs": pairs, "trips": trips,
                                       "key": a.key, "scene_set": label}))
    names = [m[0] for m in models]
    print(f"scenes: {label} (key {a.key}), {a.kind}, n {a.n} per ordered pair")
    print("seat0 \\ seat1  " + "  ".join(f"{x:>10s}" for x in names))
    cell = {(p["a"], p["b"]): p for p in pairs}
    for na in names:
        print(f"{na:>13s}  " + "  ".join(
            f"{cell[(na, nb)]['success'] if (na, nb) in cell else '-':>10}" for nb in names))
    for p in pairs:
        print(f"{p['a']:>13s} + {p['b']:<13s} success {p['success']}/{p['n']}, "
              f"failed {p['n'] - p['success']}: "
              + "  ".join(f"{ph} {p['phases'][ph]}" for ph in PHASES))
    for rel in ("same root", "met", "strangers", "scripted", "unresolved"):
        rows = [p for p in pairs if p["relation"] == rel and p["a"] != p["b"]]
        if rows:
            ok, n = sum(p["success"] for p in rows), sum(p["n"] for p in rows)
            print(f"{rel:>10s}: {ok}/{n} = {ok / n:.1%} over {len(rows)} ordered pairs "
                  f"({label} scenes)")


if __name__ == "__main__":
    main()
