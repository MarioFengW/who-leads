"""The speed work (docs/unified-env/v3/SPEED.md) changes no number: the faster code against the
code it replaces. The code of commit fdd3e59 is kept here, unchanged, as the reference: the route
search (`_old_route`), the guess-target loop (`_old_window_targets`), the lane worker loop
(`_old_worker_body`) and how the vec env put the lanes' answers together (`_old_vec_stream`).

A new lane feature goes into train_ppo.Lane (both vec envs run it). If it is off by default, these
tests keep passing and prove the old settings still give the old numbers; to cover the feature
itself, add it to `_old_worker_body` too (or to the argument lists below once it is proven)."""

import argparse
import dataclasses
import heapq
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

from who_leads.envs.tidycarry import scene as sc
from who_leads.envs.tidycarry.env import TidyCarryEnv
from who_leads.envs.tidycarry.mirror import mirror_action, mirror_obs
from who_leads.envs.tidycarry.params import Params
from who_leads.envs.tidycarry.partners import Scripted
from who_leads.envs.tidycarry.scene import (
    ROUTE_CELL,
    ROUTE_MARGIN,
    ROUTE_YAWS,
    TEST_SEED_BASE,
    Scene,
    Shape,
    route,
    route_steps,
    sample_scene,
    scene_from_seed,
    scene_from_seed_steps,
)

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts" / "tidycarry"))
import fast_vec as fv  # noqa: E402
import train_ppo as tp  # noqa: E402
from train_ppo import (  # noqa: E402  (the names the old worker loop uses)
    Reward,
    _obs,
    clearance_potential,
    make_reader,
    make_scene,
    mirror_policy_obs,
    normalized,
    parse_scenes,
    partner_in_my_frame,
    task_of,
    train_params,
    transitions_per_step,
)

# -------------------------------------------------------------------------------------------------
# scenes: the route check
# -------------------------------------------------------------------------------------------------


def _old_route(scene, params=None):
    """scene.route as it was before the speed work (commit fdd3e59), unchanged."""
    p = params or Params()
    w, h = scene.arena
    nx, ny = int(round(w / ROUTE_CELL)) + 1, int(round(h / ROUTE_CELL)) + 1
    gx = np.arange(nx) * ROUTE_CELL
    gy = np.arange(ny) * ROUTE_CELL
    centers = gx[:, None] + 1j * gy[None, :]  # (nx, ny)
    pts = sc._pair_points(p)
    fx = np.arange(int(round(w / sc.FIELD_CELL)) + 1) * sc.FIELD_CELL
    fy = np.arange(int(round(h / sc.FIELD_CELL)) + 1) * sc.FIELD_CELL
    field = sc._shape_distance(fx[:, None] + 1j * fy[None, :],
                               scene.all_walls() + scene.obstacles)
    need = ROUTE_MARGIN + sc.FIELD_CELL / math.sqrt(2)
    free = np.zeros((ROUTE_YAWS, nx, ny), dtype=bool)
    for k in range(ROUTE_YAWS):
        world = centers[..., None] + pts * np.exp(1j * math.pi * k / ROUTE_YAWS)  # (nx, ny, m)
        inside = ((world.real >= 0) & (world.real <= w) & (world.imag >= 0)
                  & (world.imag <= h)).all(-1)
        ix = np.clip(np.rint(world.real / sc.FIELD_CELL).astype(int), 0, len(fx) - 1)
        iy = np.clip(np.rint(world.imag / sc.FIELD_CELL).astype(int), 0, len(fy) - 1)
        free[k] = inside & (field[ix, iy].min(-1) >= need)

    def pose(node):
        k, x, y = node
        return (x * ROUTE_CELL, y * ROUTE_CELL, math.pi * k / ROUTE_YAWS)

    start = (*scene.start_center, scene.start_yaw)
    sx, sy = (v / ROUTE_CELL for v in scene.start_center)
    syaw = (scene.start_yaw % math.pi) / (math.pi / ROUTE_YAWS)
    entries = {}
    for x in {math.floor(sx), math.ceil(sx)}:
        for y in {math.floor(sy), math.ceil(sy)}:
            for k in {math.floor(syaw) % ROUTE_YAWS, math.ceil(syaw) % ROUTE_YAWS}:
                node = (k, x, y)
                if (0 <= x < nx and 0 <= y < ny and free[node]
                        and sc.transition_clear(scene, start, pose(node), p)):
                    entries[node] = math.dist(scene.start_center, pose(node)[:2])
    tx, ty = (v / ROUTE_CELL for v in scene.goal)
    exits = {(x, y) for x in {math.floor(tx), math.ceil(tx)}
             for y in {math.floor(ty), math.ceil(ty)}}
    moves = [(dx, dy, ROUTE_CELL * math.hypot(dx, dy)) for dx in (-1, 0, 1) for dy in (-1, 0, 1)
             if dx or dy]
    banned: set = set()  # moves (node, node) whose exact check failed
    checked: set = set()  # moves that passed
    for _ in range(200):
        dist = dict(entries)
        prev: dict = {}
        heap = [(d0, n0) for n0, d0 in entries.items()]
        heapq.heapify(heap)
        end = None
        while heap:
            d0, node = heapq.heappop(heap)
            if d0 > dist.get(node, math.inf):
                continue
            k, x, y = node
            if (x, y) in exits:
                if ("exit", node) in banned:
                    pass
                elif ("exit", node) in checked or sc.transition_clear(
                        scene, pose(node), (*scene.goal, pose(node)[2]), p):
                    checked.add(("exit", node))
                    end = node
                    break
                else:
                    banned.add(("exit", node))
            nbrs = [((k, x + dx, y + dy), c) for dx, dy, c in moves]
            nbrs += [(((k + s) % ROUTE_YAWS, x, y), 1e-3) for s in (-1, 1)]
            for n2, c in nbrs:
                _, x2, y2 = n2
                if (0 <= x2 < nx and 0 <= y2 < ny and free[n2] and (node, n2) not in banned):
                    nd = d0 + c
                    if nd < dist.get(n2, math.inf):
                        dist[n2], prev[n2] = nd, node
                        heapq.heappush(heap, (nd, n2))
        if end is None:
            return None
        path = [end]
        while path[-1] in prev:
            path.append(prev[path[-1]])
        path.reverse()
        bad = None
        for u, v in zip(path, path[1:], strict=False):
            if (u, v) in checked:
                continue
            if sc.transition_clear(scene, pose(u), pose(v), p):
                checked.add((u, v))
                checked.add((v, u))
            else:
                bad = (u, v)
                break
        if bad is None:
            poses = [start] + [pose(n) for n in path] + [(*scene.goal, pose(end)[2])]
            return round(dist[end] + math.dist(pose(end)[:2], scene.goal), 3), tuple(poses)
        banned.add(bad)
        banned.add(bad[::-1])
    return None


def _draft(task: str, seed: int) -> Scene:
    """A scene nobody checked for a route ("train" layout): some need moves banned, a few have
    no route at all."""
    return sample_scene(task, np.random.default_rng([11, sc._TASK_CODE[task], seed]), seed=seed)


def _gap_scene(gap: float) -> Scene:
    """A wall across the arena with one opening of `gap` m between start and goal."""
    half = (5.0 - gap / 2) / 2
    walls = (Shape("box", (7.0, half), half=(0.1, half)),
             Shape("box", (7.0, 10.0 - half), half=(0.1, half)))
    return Scene("Maze", 0, (14.0, 10.0), walls, (), (3.0, 5.0), 0.3, (11.0, 4.6))


ROUTE_CASES = ([("T1", s) for s in (0, 1, 2)] + [("T4", s) for s in (6, 38)]
               + [("T8", s) for s in (1, 2)] + [("Maze", s) for s in (20, 25)])


def test_route_matches_the_old_search(monkeypatch):
    """Same length and the same poses, also when exact checks fail and moves get banned (the
    search then runs again) and when there is no route."""
    failed = {"n": 0}
    real = sc.transition_clear

    def counting(*a, **k):
        ok = real(*a, **k)
        failed["n"] += not ok
        return ok

    monkeypatch.setattr(sc, "transition_clear", counting)
    scenes = [_draft(task, seed) for task, seed in ROUTE_CASES]
    scenes += [_gap_scene(0.6), _gap_scene(0.64)]
    found = []
    for scene in scenes:
        old = _old_route(scene)
        new = route.__wrapped__(scene)
        assert new == old and repr(new) == repr(old)  # repr: floats to the last bit
        found.append(old)
    assert failed["n"] >= 2 * 6  # the cases cover banned moves (counted for old and new)
    assert found[-2] is None and found[-1] is not None  # shut gap, open gap
    assert sum(r is not None for r in found) >= 9


@pytest.mark.parametrize("task,layout,seeds", [("T1", "eval", (3, 4, 1_000_000_007)),
                                               ("T4", "eval", (5,)), ("T8", "train", (5, 6)),
                                               ("Maze", "eval", (2,))])
def test_scene_in_slices_is_the_same_scene(task, layout, seeds):
    p = Params()
    for seed in seeds:
        whole = scene_from_seed(task, seed, p, layout)
        steps = scene_from_seed_steps(task, seed, p, layout)
        slices = 0
        while True:
            try:
                next(steps)
                slices += 1
            except StopIteration as done:
                sliced = done.value
                break
        assert sliced.to_json() == whole.to_json()  # every field and the route length
        assert slices > 100 if layout == "eval" else slices == 0
        if layout == "eval":  # the old search finds the route the scene was accepted with
            old = _old_route(whole, p)
            assert old == route(whole, p) and old[0] == whole.meta["geodesic_len_m"]
            assert sc._finish(route_steps(whole, p)) == old


def test_train_scene_kinds_in_slices():
    p = tp.train_params(_parse([]))
    for kind in tp.SCENE_KINDS:
        assert sc._finish(tp.make_scene_steps(kind, 12, p)).to_json() \
            == tp.make_scene(kind, 12, p).to_json()


# -------------------------------------------------------------------------------------------------
# guess targets
# -------------------------------------------------------------------------------------------------


def _old_window_targets(acts, dones, ahead):
    """guess.window_targets as it was before the speed work (commit fdd3e59), unchanged."""
    T, N = dones.shape
    tgt = np.zeros_like(acts, dtype=np.float32)
    mask = np.zeros((T, N), bool)
    total = np.zeros((N, acts.shape[2]), np.float64)
    count = np.zeros(N, int)
    for t in range(T):
        total[:], count[:] = 0.0, 0
        alive = np.ones(N, bool)
        for s in range(t, min(T, t + ahead)):
            total[alive] += acts[s][alive]
            count[alive] += 1
            alive &= ~dones[s]
        ended = ~alive
        mask[t] = ended | (count == ahead)
        tgt[t] = total / np.maximum(count, 1)[:, None]
    return tgt, mask


@pytest.mark.parametrize("steps,envs,ahead,p_done", [(64, 5, 25, 0.02), (40, 3, 1, 0.3),
                                                     (10, 2, 25, 0.0), (128, 22, 10, 0.01),
                                                     (30, 4, 7, 1.0)])
def test_window_targets_match_the_old_loop(steps, envs, ahead, p_done):
    pytest.importorskip("stable_baselines3")
    from who_leads.envs.tidycarry.guess import window_targets

    rng = np.random.default_rng(steps + ahead)
    acts = rng.uniform(-1, 1, (steps, envs, 3)).astype(np.float32)
    dones = rng.random((steps, envs)) < p_done
    old_t, old_m = _old_window_targets(acts, dones, ahead)
    new_t, new_m = window_targets(acts, dones.copy(), ahead)
    assert new_t.dtype == old_t.dtype and new_t.tobytes() == old_t.tobytes()
    assert new_m.dtype == old_m.dtype and np.array_equal(new_m, old_m)


# -------------------------------------------------------------------------------------------------
# lanes
# -------------------------------------------------------------------------------------------------


def _parse(argv):
    cap = {}
    orig = argparse.ArgumentParser.parse_args

    def grab(self, *x, **k):
        cap["a"] = orig(self, ["--output-dir", "/unused", *argv])
        raise SystemExit

    argparse.ArgumentParser.parse_args = grab
    try:
        tp.main()
    except SystemExit:
        pass
    finally:
        argparse.ArgumentParser.parse_args = orig
    return cap["a"]


def _old_worker_body(conn, lane: int, a, partners=None) -> None:
    """train_ppo._worker_body as it was before the speed work (commit fdd3e59), unchanged: the
    whole lane in one loop behind a pipe. The reference for train_ppo.Lane."""
    params = train_params(a)
    kinds, probs = parse_scenes(a.scenes)
    p_start = None
    if a.ramp_from:
        k0, p0 = parse_scenes(a.ramp_from)
        kinds = list(dict.fromkeys(kinds + k0))
        p_end = np.zeros(len(kinds))
        for k, w in zip(*parse_scenes(a.scenes), strict=True):
            p_end[kinds.index(k)] += w
        p_start = np.zeros(len(kinds))
        for k, w in zip(k0, p0, strict=True):
            p_start[kinds.index(k)] += w
        probs = p_end
    decisions = 0
    rng = np.random.default_rng([a.seed, lane])
    env = TidyCarryEnv(kinds[0], params)
    reader = make_reader(a)
    reward = Reward(a)
    radius = params.success_radius

    seats_total = transitions_per_step(a)

    def steps_done() -> int:  # PPO transitions so far (lanes step in lockstep), = num_timesteps
        return decisions * seats_total

    def set_noise() -> None:  # wrist noise 0 -> the run's value over the first N PPO transitions
        if a.noise_ramp:  # the env draws the next observation's noise from env.params
            frac = min(1.0, steps_done() / a.noise_ramp)
            env.params = dataclasses.replace(
                params, wrist_noise_force=frac * params.wrist_noise_force,
                wrist_noise_moment=frac * params.wrist_noise_moment)

    def new_episode():
        p = probs
        if p_start is not None:
            frac = min(1.0, steps_done() / max(1, a.ramp_steps))
            p = (1 - frac) * p_start + frac * probs
        kind = kinds[rng.choice(len(kinds), p=p / p.sum())]
        env.task = task_of(kind)
        seed = int(rng.integers(0, TEST_SEED_BASE))
        set_noise()
        obs, info = env.reset(scene=make_scene(kind, seed, params))
        if reader:
            reader.reset()
        for p in partners or ():
            if len(p) > 3 and p[3] is not None:  # a pool partner's own Reader
                p[3].reset()
        return _obs(env, obs), info["goal_distance"], kind

    def learner(base):  # what the learner sees: the base observation (+ the Reader's memory)
        return reader.obs(base) if reader else base

    prng = np.random.default_rng([a.seed, lane, 77])
    seat, partner, mirrored = 0, None, False
    flip = None  # self-play: the seat that plays this trip through the mirror (--self-mirror)
    self_mirror = getattr(a, "self_mirror", 0.0)
    scripted = bool(partners) and isinstance(partners[0][1], Scripted)
    weights = normalized([p[2] for p in partners], "--scripted") if scripted else None

    def pick():  # after new_episode(): a scripted partner draws its personality from the scene
        nonlocal seat, partner, mirrored, flip
        if not partners:
            flip = int(prng.integers(2)) if self_mirror and prng.random() < self_mirror else None
            return
        seat = int(prng.integers(2))
        if scripted:
            partner = partners[int(prng.choice(len(partners), p=weights))]
            partner[1].reset(env, 1 - seat, prng)
            mirrored = False
        else:
            partner = partners[int(prng.integers(len(partners)))]
            mirrored = bool(a.pool_mirror) and bool(prng.random() < a.pool_mirror)

    def partner_name() -> str:
        return partner[0] + ("~m" if mirrored else "")

    def trip_name() -> str:
        if partners:
            return f"{kind}@{partner_name()}"
        return f"{kind}~m" if flip is not None else kind

    def mine(o):
        o = np.array(learner(o), np.float32)
        if partners:
            return o[seat:seat + 1]
        if flip is not None:
            o[flip] = mirror_policy_obs(o[flip])
        return o

    def guess_targets(act):  # each learner seat: its partner's executed action, in its own frame
        if partners:
            return partner_in_my_frame(act[1 - seat])[None]
        return np.stack([partner_in_my_frame(act[1 - i], flip == i) for i in range(2)])

    obs, dist, kind = new_episode()
    pick()
    pobs = obs
    phi = clearance_potential(env, a.r_clear, a.clear_dist)
    while True:
        cmd, data = conn.recv()
        if cmd == "step":
            decisions += 1
            set_noise()
            if partners:
                if scripted:
                    pa = partner[1].act(env)[None]
                else:
                    _, pm, pn, pr = partner
                    po = mirror_obs(pobs) if mirrored else pobs  # the partner's own view
                    po = pr.obs(po) if pr else po
                    pa, _ = pm.predict(pn.normalize_obs(po[1 - seat:2 - seat]),
                                       deterministic=True)
                    pa = mirror_action(pa) if mirrored else pa
                act = np.zeros((2, 3), np.float32)
                act[seat], act[1 - seat] = data[0], pa[0]
                data = act
            else:
                data = np.array(data, np.float32).reshape(2, 3)
                if flip is not None:  # that seat chose its action in the mirrored world
                    data[flip] = mirror_action(data[flip])
            o, _, term, trunc, info = env.step(data)
            data = np.asarray(data, np.float32).reshape(2, 3)
            guess = guess_targets(data)
            if reader:
                reader.push(o, data)
            if partners and not scripted and partner[3] is not None:  # in its own (mirrored) frame
                v = mirror_obs(o) if mirrored else o
                partner[3].push(v, np.stack([mirror_action(x) for x in data]) if mirrored else data)
            if a.timeout_terminal and trunc:
                term, trunc = True, False
            scale = min(1.0, steps_done() / a.penalty_ramp) if a.penalty_ramp else 1.0
            r = reward(dist, info, radius, scale)
            if a.r_clear:
                phi2 = 0.0 if term else clearance_potential(env, a.r_clear, a.clear_dist)
                r += a.gamma * phi2 - phi
                phi = phi2
            dist = info["goal_distance"]
            o = _obs(env, o)
            ep = None
            if term or trunc:
                ep = {"outcome": info["outcome"], "clean": bool(info["clean"]),
                      "kind": trip_name(),
                      "time": info["time"], "bump_decisions": info["bump_decisions"]}
                final = mine(o)
                o, dist, kind = new_episode()
                pick()
                pobs = o
                phi = clearance_potential(env, a.r_clear, a.clear_dist)
                conn.send((mine(o), r, term, trunc, ep, final, guess))
            else:
                pobs = o
                conn.send((mine(o), r, False, False, None, None, guess))
        elif cmd == "reset":
            obs, dist, kind = new_episode()
            pick()
            pobs = obs
            phi = clearance_potential(env, a.r_clear, a.clear_dist)
            conn.send(mine(obs))
        elif cmd == "close":
            conn.close()
            return


def _old_vec_stream(a, old_partners, actions):
    """What LaneVecEnv (commit fdd3e59) returned step by step, without processes: every lane's old
    worker loop is played with its share of the actions, then the answers are put together
    exactly as its `reset` and `step_wait` did. Returns ([reset obs, (obs, rewards, dones, infos,
    guess, dones) per step], trip records)."""
    seats = [1 if tp.lane_kind(a, lane) != "self" else 2 for lane in range(a.lanes)]
    cut = np.cumsum([0] + seats)
    sent = []
    for lane in range(a.lanes):
        mine = [("step", np.asarray(x).reshape(-1, 3)[cut[lane]:cut[lane + 1]]) for x in actions]
        pipe = _Pipe([("reset", None)] + mine)
        with pytest.raises(EOFError):
            _old_worker_body(pipe, lane, a, old_partners(lane))
        sent.append(pipe.sent)
    out, episodes = [np.concatenate([s[0] for s in sent])], []
    for t in range(1, len(actions) + 1):
        obs, rews, dones, infos, guess = [], [], [], [], []
        for s, n in zip(sent, seats, strict=True):
            o, r, term, trunc, ep, final, g = s[t]
            obs.append(o)
            guess.append(g)
            rews += [r] * n
            dones += [term or trunc] * n
            for i in range(n):
                info = {}
                if ep is not None:
                    info["terminal_observation"] = final[i]
                    info["TimeLimit.truncated"] = bool(trunc and not term)
                    if i == 0:
                        info["episode_outcome"] = ep
                        episodes.append(ep)
                infos.append(info)
        out.append((np.concatenate(obs), np.array(rews, np.float32), np.array(dones), infos,
                    np.concatenate(guess), np.array(dones)))
    return out, episodes


@pytest.fixture
def short_trips(monkeypatch):
    """Trips of at most 2 s, so a short test also meets the time limit (old and new lanes)."""
    real = tp.train_params

    def short(a):
        return dataclasses.replace(real(a), time_limit=2.0)

    monkeypatch.setattr(tp, "train_params", short)
    import lanes
    monkeypatch.setattr(lanes, "train_params", short)  # the name Lane reads (lanes.py)
    monkeypatch.setitem(globals(), "train_params", short)  # the name _old_worker_body uses


def _actions(seats: int, steps: int, seed: int) -> list[np.ndarray]:
    """Random pushes (grips let go, posts get hit), standing still (the time limit) and a steady
    carry, in turns."""
    rng = np.random.default_rng(seed)
    out = []
    for t in range(steps):
        phase = (t // 60) % 3
        if phase == 0:
            out.append(rng.uniform(-1, 1, (seats, 3)).astype(np.float32))
        elif phase == 1:
            out.append(np.zeros((seats, 3), np.float32))
        else:
            out.append(np.tile(np.array([0.3, 0.1, 0.0], np.float32), (seats, 1))
                       + rng.normal(0, 0.05, (seats, 3)).astype(np.float32))
    return out


class _Pipe:
    """A worker's pipe end that plays a list of commands and keeps what the worker sends."""

    def __init__(self, cmds):
        self.cmds, self.sent = iter(cmds), []

    def recv(self):
        try:
            return next(self.cmds)
        except StopIteration:
            raise EOFError from None

    def send(self, x):
        self.sent.append(x)


def _same(a, b) -> bool:
    """Equal to the last bit, types included (arrays, numbers, records, None)."""
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        return (isinstance(a, np.ndarray) and isinstance(b, np.ndarray) and a.dtype == b.dtype
                and a.shape == b.shape and a.tobytes() == b.tobytes())
    if isinstance(a, (tuple, list)):
        return (type(a) is type(b) and len(a) == len(b)
                and all(_same(x, y) for x, y in zip(a, b, strict=True)))
    if isinstance(a, dict):
        return (isinstance(b, dict) and list(a) == list(b)
                and all(_same(a[k], b[k]) for k in a))
    return type(a) is type(b) and repr(a) == repr(b)


ADAPTIVE = ["--scenes", "T1:0.4,T1e:0.4,empty-short:0.2", "--contact-ends", "--reader", "5",
            "--reader-long", "5", "--guess-coef", "0.5", "--self-mirror", "0.5", "--r-idle",
            "0.003", "--r-spin", "0.05", "--r-bump", "0.05", "--seed", "1"]
EVERYTHING = ["--scenes", "T1:0.3,T1e:0.2,T4:0.1,T1clear:0.1,T1small:0.1,empty-long:0.2",
              "--ramp-from", "empty-short:0.7,T1e:0.3", "--ramp-steps", "1500", "--penalty-ramp",
              "1000", "--noise-ramp", "1200", "--r-clear", "0.3", "--r-strain", "0.5",
              "--timeout-terminal", "--reader", "2", "--self-mirror", "1.0", "--seed", "4"]


def _lane_streams(a, lane: int, old_partners, new_partners, steps: int, ahead: int):
    seats = 1 if old_partners else 2
    acts = _actions(seats, steps, seed=lane)
    pipe = _Pipe([("reset", None)] + [("step", x) for x in acts])
    with pytest.raises(EOFError):
        _old_worker_body(pipe, lane, a, old_partners)
    new = tp.Lane(a, lane, new_partners, ahead)
    got = [new.reset()]
    for t, x in enumerate(acts):
        if t % 3 == 0:  # some spare moments, as between decisions
            for depth in range(ahead):
                new.prefetch(depth)
        got.append(new.step(x))
    return pipe.sent, got


def _old_scripted(a):
    return [(f"s:{s}", Scripted(s), w) for s, w in tp.scripted_spec(a)]


def _check_lane(old, new, a, steps: int) -> None:
    assert len(old) == len(new) == steps + 1
    for t, (x, y) in enumerate(zip(old, new, strict=True)):
        assert _same(x, y), f"step {t}"
    trips = [x[4] for x in old[1:] if x[4]]
    assert len(trips) >= 8 and {"timeout", "detach"} <= {e["outcome"] for e in trips}
    assert any(x[3] for x in old[1:]) != bool(a.timeout_terminal)  # truncations, unless terminal


@pytest.mark.parametrize("argv,kind,ahead", [(ADAPTIVE, "self", 2), (ADAPTIVE, "scripted", 0),
                                             (EVERYTHING, "self", 3), (EVERYTHING, "scripted", 2)])
def test_lane_sends_what_the_old_worker_sent(short_trips, argv, kind, ahead):
    """Observations, rewards, ends, trip records, final observations and guess targets of one
    lane, step by step over many trips: the old worker loop against train_ppo.Lane."""
    extra = ["--scripted", "easy:2,firm:2,mild:1,changer:1,wrong:1", "--scripted-lanes", "8"]
    a = _parse(argv + ["--lanes", "8"] + (extra if kind == "scripted" else []))
    lane = 3
    assert tp.lane_kind(a, lane) == kind
    old, new = _lane_streams(a, lane, _old_scripted(a) if kind == "scripted" else None,
                             tp.lane_partners(a, lane, None), 420, ahead)
    _check_lane(old, new, a, 420)


def test_pipe_worker_is_the_lane(short_trips):
    """`--vec-env pipe` is a loop around the same Lane."""
    a = _parse(ADAPTIVE + ["--lanes", "2"])
    acts = _actions(2, 150, seed=1)
    cmds = [("reset", None)] + [("step", x) for x in acts]
    old, new = _Pipe(cmds), _Pipe(cmds)
    for body, pipe in ((_old_worker_body, old), (tp._worker_body, new)):
        with pytest.raises(EOFError):
            body(pipe, 1, a)
    assert len(new.sent) == 151 and all(_same(x, y) for x, y in zip(old.sent, new.sent,
                                                                    strict=True))


def test_looking_ahead_leaves_the_scene_stream_alone():
    a = _parse(ADAPTIVE + ["--lanes", "2"])
    lane = tp.Lane(a, 0, None, ahead=3)
    lane.reset()
    state = lane.rng.bit_generator.state
    coming = [lane._draw(lane.rng) for _ in range(3)]
    lane.rng.bit_generator.state = state
    lane._plan()
    assert lane.rng.bit_generator.state == state
    exam = [key for key in coming if key[0] in tp.EXAM_LIKE]
    assert list(lane.jobs) == list(dict.fromkeys(exam))
    while any(lane.prefetch(d) for d in range(3)):
        pass
    assert all(isinstance(job, Scene) for job in lane.jobs.values())
    for (kind, seed), job in lane.jobs.items():
        assert job.to_json() == tp.make_scene(kind, seed, lane.params).to_json()


def test_lanes_are_spread_evenly():
    a = _parse(["--lanes", "16", "--pool", "x=/nowhere.zip", "--pool-lanes", "4", "--scripted",
                "easy", "--scripted-lanes", "6"])
    groups = fv.assign(a, 8)
    assert sorted(i for g in groups for i in g) == list(range(16))
    assert all(len(g) == 2 for g in groups)
    assert max(sum(tp.lane_kind(a, i) == "pool" for i in g) for g in groups) == 1
    assert sorted(len(g) for g in fv.assign(a, 6)) == [2, 2, 3, 3, 3, 3]


# -------------------------------------------------------------------------------------------------
# the whole vec env, with frozen partners (needs stable-baselines3)
# -------------------------------------------------------------------------------------------------


def _partner(folder: Path, reader: tuple[int, int], seed: int, guess: bool = False) -> str:
    """A pool partner with random weights and normalizer statistics, saved like a run."""
    import gymnasium as gym
    import torch
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

    from who_leads.envs.tidycarry.guess import GuessPolicy

    n = tp.policy_obs_dim(*reader)

    class Box(gym.Env):
        observation_space = gym.spaces.Box(-np.inf, np.inf, (n,), np.float32)
        action_space = gym.spaces.Box(-1, 1, (3,), np.float32)

    folder.mkdir(parents=True)
    venv = VecNormalize(DummyVecEnv([Box]))
    rng = np.random.default_rng(seed)
    venv.obs_rms.mean, venv.obs_rms.var = rng.normal(0, 0.3, n), rng.uniform(0.2, 2.0, n)
    model = PPO(GuessPolicy if guess else "MlpPolicy", venv, seed=seed, device="cpu",
                policy_kwargs={"net_arch": [32, 32]})
    with torch.no_grad():
        model.policy.action_net.weight *= 20  # lively pushes instead of near zero
    model.save(folder / "model.zip")
    venv.save(str(folder / "vecnormalize.pkl"))
    (folder / "cmd.txt").write_text(
        "test partner\n" + json.dumps({"reader": reader[0], "reader_long": reader[1]}))
    return str(folder / "model.zip")


def test_frozen_partner_acts_like_predict(tmp_path):
    pytest.importorskip("stable_baselines3")
    rng = np.random.default_rng(0)
    for i, (reader, guess) in enumerate((((0, 0), False), ((2, 1), True))):
        model, norm, _ = tp.load_partner(_partner(tmp_path / f"p{i}", reader, i, guess))
        frozen = tp.FrozenPartner(model, norm)
        assert frozen.direct
        for _ in range(200):
            row = rng.normal(0, 2, (1, tp.policy_obs_dim(*reader))).astype(np.float32)
            want = model.predict(norm.normalize_obs(row), deterministic=True)[0]
            assert _same(frozen.act(row), want)


def test_frozen_partner_refuses_custom_layers():
    """A policy with its own feature extractor (here: flips obs[:, 0] above 5) must keep SB3's
    predict, even if sample rows happen to agree; it must act like predict everywhere."""
    pytest.importorskip("stable_baselines3")
    import gymnasium as gym
    import torch
    from stable_baselines3 import PPO
    from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

    class Flip(BaseFeaturesExtractor):
        def __init__(self, space):
            super().__init__(space, space.shape[0])

        def forward(self, x):
            x = x.clone()
            x[:, 0] = torch.where(x[:, 0] > 5, -x[:, 0], x[:, 0])
            return x

    class Box(gym.Env):
        observation_space = gym.spaces.Box(-np.inf, np.inf, (4,), np.float32)
        action_space = gym.spaces.Box(-1, 1, (3,), np.float32)

    norm = VecNormalize(DummyVecEnv([Box]), norm_obs=True, clip_obs=1e9)
    norm.training = False
    model = PPO("MlpPolicy", norm, seed=0, device="cpu",
                policy_kwargs={"features_extractor_class": Flip, "net_arch": [8]})
    with torch.no_grad():
        model.policy.action_net.weight.mul_(50.0)
    frozen = tp.FrozenPartner(model, norm)
    assert not frozen.direct
    row = np.array([[8.0, 0.0, 0.0, 0.0]], np.float32)
    want = model.predict(norm.normalize_obs(row), deterministic=True)[0]
    assert _same(frozen.act(row), want)


@pytest.mark.parametrize("bad", [["--workers", "-1"], ["--prefetch", "-2"],
                                 ["--collect-threads", "0"], ["--torch-threads", "0"],
                                 ["--spin-ms", "nan"], ["--spin-ms", "-1"],
                                 ["--spin-ms", "inf"]])
def test_bad_speed_settings_refused_before_any_write(tmp_path, bad):
    out = tmp_path / "run"
    with pytest.raises(SystemExit):
        tp.check_partner_args(_parse(bad))
    import subprocess

    r = subprocess.run([sys.executable, str(Path(tp.__file__)), "--output-dir", str(out),
                        "--lanes", "2", "--robot-steps", "64", *bad], capture_output=True,
                       text=True)
    assert r.returncode != 0 and not out.exists(), r.stderr[-300:]


def _vec_stream(a, actions):
    venv = tp.make_vec_env(a)
    try:
        out = [venv.reset()]
        for x in actions:
            venv.step_async(x)
            obs, rews, dones, infos = venv.step_wait()
            out.append((obs, rews, dones, infos, *venv.guess_log[-1]))
        return out, list(venv.episodes)
    finally:
        venv.close()


def _pool_args(tmp_path, argv):
    pool = (f"plain={_partner(tmp_path / 'plain', (0, 0), 1)},"
            f"reads={_partner(tmp_path / 'reads', (2, 1), 2, guess=True)}")
    return argv + ["--lanes", "7", "--pool", pool, "--pool-lanes", "2", "--pool-mirror", "0.5",
                   "--scripted", "easy:2,firm:2,mild:1,changer:1,wrong:1", "--scripted-lanes",
                   "2", "--n-steps", "50"]


def _old_partners(a):
    """lane -> the partners the old `_worker` gave its worker loop: (name, SB3 model, normalizer,
    the partner's own Reader) for a pool lane, scripted partners for a scripted lane."""
    pool = [(name, *tp.load_partner(path)[:2], path) for name, path in tp.pool_spec(a)]

    def of(lane: int):
        kind = tp.lane_kind(a, lane)
        if kind == "pool":
            return [(name, model, norm, tp.make_reader(tp.run_cfg(path) or {}))
                    for name, model, norm, path in pool]
        return _old_scripted(a) if kind == "scripted" else None

    return of


@pytest.mark.parametrize("argv", [ADAPTIVE, EVERYTHING])
def test_pool_lane_sends_what_the_old_worker_sent(tmp_path, short_trips, argv):
    """A lane with frozen partners (one with its own Reader, half the trips mirrored): the old
    worker loop with SB3's predict against train_ppo.Lane with FrozenPartner."""
    pytest.importorskip("stable_baselines3")
    a = _parse(_pool_args(tmp_path, argv))
    old, new = _lane_streams(a, 1, _old_partners(a)(1), tp.lane_partners(a, 1, tp.load_pool(a)),
                             420, 2)
    _check_lane(old, new, a, 420)
    names = {x[4]["kind"] for x in old[1:] if x[4]}
    assert any("@plain" in k for k in names) and any("@reads" in k for k in names)
    assert any(k.endswith("~m") for k in names) and any(not k.endswith("~m") for k in names)


@pytest.mark.parametrize("argv", [ADAPTIVE, EVERYTHING])
def test_both_vec_envs_give_the_old_stream(tmp_path, short_trips, argv):
    """Pool lanes, scripted lanes and self-play lanes together: what SB3 gets from the pipes and
    from the fast lanes (different worker counts, with and without building scenes ahead and
    polling) equals what the old vec env returned, step by step: observations, rewards, dones,
    info dicts (final observations, truncation flags, trip records), guess-log entries and the
    list of trips."""
    pytest.importorskip("stable_baselines3")
    base = _pool_args(tmp_path, argv)
    a = _parse(base)
    actions = _actions(tp.transitions_per_step(a), 260, seed=9)
    old, old_trips = _old_vec_stream(a, _old_partners(a), actions)
    assert len(old_trips) >= 25
    names = {e["kind"] for e in old_trips}
    assert any("@plain" in k for k in names) and any("@reads" in k for k in names)
    assert any(k.endswith("~m") and "@" in k for k in names)  # a mirrored pool partner
    assert any(k.endswith("~m") and "@" not in k for k in names)  # a mirrored self-play seat
    assert any("@s:" in k for k in names)
    for how in (["--vec-env", "pipe"], ["--workers", "3"], ["--workers", "1", "--prefetch", "0"],
                ["--workers", "7", "--spin-ms", "0", "--prefetch", "1"]):
        new, new_trips = _vec_stream(_parse(base + how), actions)
        for t, (x, y) in enumerate(zip(old, new, strict=True)):
            assert _same(x, y), f"{how}: step {t}"
        assert _same(old_trips, new_trips), how


def test_a_failing_lane_stops_the_trainer(monkeypatch):
    a = _parse(["--lanes", "2", "--scenes", "empty-short"])
    monkeypatch.setattr(tp.Lane, "step", lambda self, data: 1 / 0)
    lanes = fv.FastLanes(a, workers=2)
    try:
        lanes.reset()
        with pytest.raises(RuntimeError, match="ZeroDivisionError"):
            lanes.step(np.zeros((4, 3), np.float32))
    finally:
        lanes.close()
