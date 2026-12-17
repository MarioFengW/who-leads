"""Eval-only One-Post Floor test: a saved model with itself, or two different saved models.

Scenes: onepost.eval_scenes(N) from seeds SeedSequence([--eval-key, k]) (half BLOCKED, half CLEAR);
training never draws from these seed trees. Each end normalizes its own observation with its own
VecNormalize statistics (sb3_stranger_eval.load). With two models both end assignments (AB, BA) run.

Per episode: outcome; success = Bar centre held inside 25 cm for 2 s (the training finish);
ok25 = ends within 25 cm without collision/detach/drop; ok8 = ends within 8 cm without them;
which side of the post the Bar passed (left/right of the start->goal line, BLOCKED scenes);
p95 wrist force. The Bar path is saved every 5 decisions for plots.

usage: onepost_eval.py A [B] OUT_JSON [--modes ...] [--n 100] [--eval-key 20261216] [--workers 8]
A, B = RUN_DIR or RUN_DIR:STEPS (optionally @mirror).

--task corridor: corridor.eval_scenes(N) from seeds SeedSequence([--eval-key (default 20261227), k]) (N a
multiple of 4: east-/west-bound x post offset north/south, N/4 each; every scene BLOCKED). Each row also
carries direction, offset_side and passage_world (north/south side of the post the Bar passed, clean episodes
that got past it); the summary is split by direction x offset side x passing side.
"""
import argparse
import dataclasses
import json
import sys
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, "scripts/carry3d")
from collections import Counter  # noqa: E402

from sb3_pair import FAILURES, PairEnv, count_waypoint_trip  # noqa: E402
from sb3_stranger_eval import Seat, enable_fast_act, load, time_left  # noqa: E402

from cocarry import corridor  # noqa: E402
from cocarry import onepost as op  # noqa: E402
from cocarry import postfloor as pf  # noqa: E402
from cocarry.waypoint import BASE_CASES, CASES as WAYPOINT_CASES  # noqa: E402

_AGENTS = {}
_NO_POST = [False]
_NOISE = [None]  # (std, noise_seed) with --sample-std
_TASK = ["onepost"]


def _init(specs, no_post=False, time_obs=None, noise=None, task="onepost"):
    """time_obs is unused (each model's layout is read from its saved scaler); kept for old callers.
    noise = (std, seed): every end samples its actions with its log std set to log(std)."""
    _NO_POST[0], _NOISE[0], _TASK[0] = no_post, noise, task
    for name, spec in specs.items():
        _AGENTS[name] = load(spec)
        enable_fast_act(_AGENTS[name])  # same actions, less per-decision overhead
        if noise is not None:
            set_sampling(_AGENTS[name], noise[0])


def set_sampling(agent, std):
    """Make `agent` sample actions (SB3 Gaussian, then clipped) with a fixed spread `std`."""
    import torch

    with torch.no_grad():
        agent.model.policy.log_std.fill_(float(np.log(std)))
    agent.stochastic = True


def run_one(job):
    order, mode, k, scene, eval_key, seed_k, *rest = job  # optional 7th item: the waypoint case (None = off)
    case = rest[0] if rest else None
    task = _TASK[0]
    sc = corridor.as_scene(scene) if task == "corridor" else op.Scene(*scene)
    ends = [_AGENTS[order[0]], _AGENTS[order[1]]]
    holds = {getattr(a, "action_hold", 1) for a in ends}
    if len(holds) != 1:
        raise ValueError(f"the two ends were trained with different --action-hold values {holds}")
    from sb3_pair import agreed_obs_features
    # --waypoint-cases: the same env seed under every case and order, so the same matched spot (cocarry.waypoint
    # probe); bonus 0 (hits recorded, reward unused). If no end reads slot 6 (plain or --waypoint-hidden models),
    # the env does not write it at all (hidden); otherwise each Seat zeroes it for an end that does not read it.
    # --waypoint-done-flag: entry 103 is written if an end reads it; Seat zeroes it for an end trained without it.
    hidden = not any(getattr(a, "waypoint", False) for a in ends)
    done_flag = any(getattr(a, "waypoint_done_flag", False) for a in ends)
    env = PairEnv(eval_key * 1000 + seed_k, 4.8, 0.25, 1.0, info_mode=mode,
                  task=task, start_goal=sc.as_tuple(), no_post=_NO_POST[0], action_hold=holds.pop(),
                  **({"waypoint_bonus": 0.0, "waypoint_case": case, "waypoint_hidden": hidden,
                      "waypoint_done_flag": done_flag} if case else {}),
                  **agreed_obs_features(ends))  # the inputs both ends were trained with (refused if they differ)
    # the env gives the default layout; each Seat builds its own model's (frames, time left)
    if _NOISE[0] is not None:  # one torch stream per (noise seed, episode): order-independent
        import torch
        torch.manual_seed(int(np.random.SeedSequence(
            [_NOISE[0][1], eval_key, seed_k, ["AB", "BA", "AA"].index(order),
             sum(map(ord, mode))]).generate_state(1)[0]))
    obs, _ = env.reset()
    seats = [Seat(agent, waypoint_ok=case is not None) for agent in ends]
    path, steps = [list(sc.start)], 0
    while True:
        left = time_left(env)
        action = np.stack([seat.act(obs[end], left) for end, seat in enumerate(seats)])
        obs, _, term, trunc, info = env.step(action)
        steps += 1
        path.append([float(v) for v in env.last_bar_xy])
        if term or trunc:
            break
    outcome = info["outcome"]
    end = np.asarray(path[-1])
    d = float(np.linalg.norm(end - np.asarray(sc.goal)))
    clean = outcome not in FAILURES
    extra = {}
    if case:  # per end (end 0 = order[0]); a hit = within 0.4 m on a clean decision; probe = the hidden matched spot
        w = info["waypoint"]
        # assigned_i = case gives end i a spot (nominal; it is scored); sees_i = end i's model actually read it
        # (a model trained without the waypoint has slot 6 hidden by Seat), so a nominal "both" with one plain
        # model is really one informed end
        assigned = w["assigned"]  # the finished trip's draw (env.wp already holds the next trip's)
        extra = {"waypoint_case": case, "hit0": int(w["hit"][0]), "hit1": int(w["hit"][1]),
                 "hit_decision": w["hit_decision"], "probe_hit": int(w["probe_hit"]),
                 "probe_spot": [round(float(v), 6) for v in w["probe"]],
                 # both ends' spots and sides (+1 left / -1 right of travel, 0 = no spot) and the probe's side, so
                 # every matched diagnostic (joint hits, first hitter, passing side vs spot side) can be recomputed
                 "spots": [None if p is None else [round(float(v), 6) for v in p] for p in w["spots"]],
                 "spot_sides": [int(v) for v in w["sides"]], "probe_side": int(w["probe_side"]),
                 "assigned0": int(assigned[0]), "assigned1": int(assigned[1]),
                 "sees0": int(assigned[0] and bool(getattr(ends[0], "waypoint", False))),
                 "sees1": int(assigned[1] and bool(getattr(ends[1], "waypoint", False))),
                 "hidden0": int(bool(getattr(ends[0], "waypoint_hidden", False))),
                 "hidden1": int(bool(getattr(ends[1], "waypoint_hidden", False))),
                 "done_flag0": int(bool(getattr(ends[0], "waypoint_done_flag", False))),
                 "done_flag1": int(bool(getattr(ends[1], "waypoint_done_flag", False)))}
    if task == "corridor":
        world = corridor.passing_side_world(sc, np.asarray(path))
        extra = {"direction": sc.direction, "offset_side": sc.offset_side,
                 "passage_world": world if clean else None, "side_world": world}
    return {**extra, "order": order, "mode": mode, "k": k, "label": sc.label, "trip": sc.trip,
            "radius": sc.radius, "outcome": outcome, "success": int(outcome == "success"),
            "ok25": int(clean and d <= 0.25), "ok8": int(clean and d <= 0.08),
            "end_dist_m": round(d, 4), "decisions": steps,
            # side: raw line crossing (any episode); passage_side: only BLOCKED episodes that
            # got past the post without collision/detach/drop
            "passage_side": (op.passing_side(sc, np.asarray(path))
                             if sc.label == "BLOCKED" and clean else None),
            "side": op.passing_side(sc, np.asarray(path)),
            "p95_wrist_force_n": round(float(np.percentile(env.step_forces, 95)), 2),
            "path": [[round(x, 3), round(y, 3)] for x, y in path[::5] + [path[-1]]]}


def summary_keys(r):
    """Table cells a row counts in. One-Post: its label and ALL. Corridor: ALL, its direction, direction x post
    offset side, and direction x offset side x passing side (pass_north / pass_south / pass_none = no clean
    passage)."""
    o, m = r["order"], r["mode"]
    if "waypoint_case" in r:  # every cell split by waypoint case
        c = "wp_" + r["waypoint_case"]
        return ((o, m, r["label"], c), (o, m, "ALL", c))
    if "direction" not in r:
        return ((o, m, r["label"]), (o, m, "ALL"))
    d, off = r["direction"], "post_" + r["offset_side"]
    return ((o, m, "ALL"), (o, m, d), (o, m, d, off), (o, m, d, off, "pass_" + (r["passage_world"] or "none")))


def waypoint_trip_of_row(r) -> dict:
    """A --waypoint-cases row as sb3_pair.waypoint_trip's record (end i = the model at end i of the row's order)."""
    return {"case": r["waypoint_case"], "label": r["label"], "outcome": r["outcome"],
            "hit": [r["hit0"], r["hit1"]], "hit_decision": list(r["hit_decision"]),
            "spot_sides": list(r["spot_sides"]), "probe_side": r["probe_side"], "probe_hit": r["probe_hit"],
            "passing_side": r["passage_side"]}


def summarize(rows):
    table = defaultdict(lambda: defaultdict(int))
    for r in rows:
        for key in summary_keys(r):
            t = table[key]
            t["n"] += 1
            for f in ("ok25", "ok8"):
                t[f] += r[f]
            t[r["outcome"]] += 1  # counts "success" too (once)
            t.setdefault("success", 0)
            if r["side"]:
                t["side_" + r["side"]] += 1
            if r.get("passage_side"):
                t["passage_" + r["passage_side"]] += 1
            if r.get("passage_world"):
                t["passage_" + r["passage_world"]] += 1
            if "waypoint_case" in r:  # raw counts: hits per end, both / neither, hits on successful trips, probe
                for f in ("hit0", "hit1", "probe_hit", "sees0", "sees1"):
                    t[f] += r[f]
                t["both_hit"] += r["hit0"] and r["hit1"]
                t["neither_hit"] += not (r["hit0"] or r["hit1"])
                t["hit0_success"] += r["hit0"] and r["success"]
                t["hit1_success"] += r["hit1"] and r["success"]
                if "spot_sides" in r:  # matched diagnostics, the same counts as sb3_pair's end-of-run eval ("m_" keys)
                    m = Counter()
                    count_waypoint_trip(m, waypoint_trip_of_row(r))
                    for f, v in m.items():
                        t["m_" + f] += v
    return {" ".join(k): dict(v) for k, v in sorted(table.items())}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("specs", nargs="+", help="A [B] OUT_JSON")
    p.add_argument("--modes", nargs="+",
                   default=["both", "informed_minus", "informed_plus", "both_blind"])
    p.add_argument("--n", type=int, default=100,
                   help="scenes (onepost: half BLOCKED, half CLEAR; corridor: a multiple of 4)")
    p.add_argument("--task", choices=["onepost", "corridor", "postfloor"], default="onepost",
                   help="corridor = the corridor scenes of src/cocarry/corridor.py; postfloor = Post Floor "
                        "(src/cocarry/postfloor.py, half BLOCKED / half CLEAR here) (the model's training task is "
                        "not checked)")
    p.add_argument("--eval-key", type=int,
                   help=f"default {op.ONEPOST_EVAL_KEY} (onepost) / {corridor.CORRIDOR_EVAL_KEY} (corridor) / "
                        f"{pf.POSTFLOOR_EVAL_KEY} (postfloor)")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--no-post", action="store_true", help="post parked outside the walls")
    p.add_argument("--sample-std", type=float,
                   help="sample actions with this fixed spread (linear std) instead of the mean")
    p.add_argument("--noise-seed", type=int, help="with --sample-std (>= 0; default 0)")
    p.add_argument("--post-radius", type=float, metavar="R",
                   help="eval-only: every scene's post radius set to R m (same starts, goals, post centres and "
                        "labels; e.g. to test a --post-ladder rung). R in (0, 0.45]; a scene whose start or goal "
                        "would then be too close to the post is refused")
    p.add_argument("--waypoint-cases", nargs="+", choices=list(WAYPOINT_CASES),
                   help="run every scene under these private-waypoint cases (cocarry.waypoint; end i = the model "
                        "at end i of each order; same = both ends hold the matched spot). Default: end0 end1 both "
                        "none if a model was trained with the waypoint (also --waypoint-hidden), plus same if a model "
                        "trained with it; else off. With plain or --waypoint-hidden models the slot is kept at 0 for "
                        "them and only the probe/hits are scored")
    p.add_argument("--time-obs", action="store_true",
                   help="not needed: each model's frames and time-left input are read from its saved files")
    a = p.parse_args()
    if a.n < 2 or a.n % 2:
        p.error("--n must be even (half BLOCKED, half CLEAR)")
    if a.task == "corridor" and a.n % 4:
        p.error("--task corridor: --n must be a multiple of 4 (direction x post offset side)")
    if a.task != "onepost" and a.post_radius is not None:
        p.error("--post-radius is a One-Post option (its scene check is for the open floor)")
    if a.eval_key is None:
        a.eval_key = {"corridor": corridor.CORRIDOR_EVAL_KEY, "postfloor": pf.POSTFLOOR_EVAL_KEY}.get(
            a.task, op.ONEPOST_EVAL_KEY)
    if a.sample_std is not None and not (np.isfinite(a.sample_std) and a.sample_std > 0):
        p.error("--sample-std must be finite and > 0")
    if a.noise_seed is not None and (a.sample_std is None or a.noise_seed < 0):
        p.error("--noise-seed needs --sample-std and a value >= 0")
    noise = None if a.sample_std is None else (a.sample_std, a.noise_seed or 0)
    tag = "" if noise is None else f"SAMPLED std={noise[0]} seed={noise[1]} (not a split-test number) "
    if tag:
        print(f"=== {tag}===", flush=True)
    *models, out = a.specs
    specs = {"A": models[0], "B": models[-1]}
    orders = ["AB", "BA"] if len(models) == 2 else ["AA"]
    if a.workers > 1:
        import torch

        # One torch thread BEFORE the parent's first torch op (load builds the policy: orthogonal init runs
        # multi-threaded LAPACK). Otherwise the parent starts an OpenMP thread team, the forked pool workers
        # inherit its state without its threads, and their own load deadlocks in orthogonal_ (seen on a
        # laptop without OMP_NUM_THREADS=1). Lab launches already export OMP_NUM_THREADS=1, so same numbers.
        torch.set_num_threads(1)
    loaded = {}
    for spec in set(specs.values()):
        agent = loaded[spec] = load(spec)  # fail here, not in every pool worker
        if noise is not None and getattr(agent.model, "use_sde", False):
            p.error(f"--sample-std cannot be used with a gSDE model ({spec}): its noise is state-dependent")
    from sb3_pair import agreed_obs_features
    try:
        agreed_obs_features(loaded.values())
    except ValueError as e:
        p.error(str(e))
    for spec, agent in loaded.items():
        if getattr(agent, "task", None) not in (None, a.task) and not (a.task == "onepost" and agent.task is None):
            p.error(f"{spec} was trained on --task {agent.task}, not --task {a.task}")
    trained = [getattr(ag, "waypoint_cases", []) for ag in loaded.values()]
    if a.waypoint_cases is None and any(trained):
        a.waypoint_cases = list(BASE_CASES) + (["same"] if any("same" in t for t in trained) else [])
    if a.waypoint_cases and (a.task not in ("onepost", "postfloor") or a.no_post or set(a.modes) != {"both"}):
        p.error("--waypoint-cases needs --task onepost/postfloor with the post and --modes both (the spot is "
                "given in the goal-line frame)")
    if a.task == "corridor":
        scenes = corridor.eval_scenes(a.n, key=a.eval_key)
    elif a.task == "postfloor":  # half / half, BLOCKED j = draw 2j, CLEAR j = draw 2j + 1 (as One-Post)
        scenes = pf.eval_scenes(a.n, key=a.eval_key, blocked_share=0.5)
    else:
        scenes = op.eval_scenes(a.n, key=a.eval_key)
    if a.post_radius is not None:
        if not (np.isfinite(a.post_radius) and 0 < a.post_radius <= op.POST_RADIUS[1]):
            p.error(f"--post-radius must be in (0, {op.POST_RADIUS[1]}]")
        scenes = [dataclasses.replace(sc, radius=float(a.post_radius)) for sc in scenes]
        bad = [k for k, sc in enumerate(scenes)
               if not op._post_ok(np.asarray(sc.post), sc.radius, np.asarray(sc.start), np.asarray(sc.goal))]
        if bad:
            p.error(f"--post-radius {a.post_radius}: scenes {bad} would put the post too close to a start, goal "
                    "or wall")
        tag += f"POST RADIUS {a.post_radius} m (not the test radius) "
        print(f"=== {tag}===", flush=True)
    # seed_k = the scene's own draw index in eval_scenes (BLOCKED j -> 2j, CLEAR j -> 2j+1), so a
    # scene gets the same reset seed whatever --n is (the list index k shifts with --n).
    half = len(scenes) // 2
    seed_ks = [2 * k if k < half else 2 * (k - half) + 1 for k in range(len(scenes))]
    if a.task == "corridor":  # corridor scene k is already the k-th draw
        seed_ks = list(range(len(scenes)))
    jobs = [(o, m, k, (sc.start, sc.goal, sc.post, sc.radius, sc.label), a.eval_key, seed_ks[k], c)
            for o in orders for m in a.modes for c in (a.waypoint_cases or [None]) for k, sc in enumerate(scenes)]
    if a.workers == 1:  # in this process (single-process machines)
        _init(specs, a.no_post, a.time_obs, noise, a.task)
        rows = [run_one(job) for job in jobs]
    else:
        with Pool(a.workers, initializer=_init, initargs=(specs, a.no_post, a.time_obs, noise, a.task)) as pool:
            rows = pool.map(run_one, jobs, chunksize=4)
    summary = summarize(rows)
    for key, t in summary.items():
        print(tag + key, f"success {t['success']}/{t['n']} ok25 {t['ok25']} ok8 {t['ok8']} "
              f"detach {t.get('detach', 0)} collision {t.get('collision', 0)} "
              f"timeout {t.get('timeout', 0)} sides L{t.get('side_left', 0)}/R{t.get('side_right', 0)} "
              f"passages L{t.get('passage_left', 0)}/R{t.get('passage_right', 0)}"
              + (f" N{t.get('passage_north', 0)}/S{t.get('passage_south', 0)}" if a.task == "corridor" else ""),
              flush=True)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps({"models": models, **({"task": a.task} if a.task != "onepost" else {}),
                                     **({"waypoint_cases": a.waypoint_cases} if a.waypoint_cases else {}),
                                     "eval_key": a.eval_key, "n": len(scenes),
                                     "no_post": a.no_post, "sample_std": a.sample_std,
                                     "post_radius": a.post_radius,
                                     "noise_seed": noise[1] if noise else None,
                                     "summary": summary, "rows": rows}) + "\n")


if __name__ == "__main__":
    main()
