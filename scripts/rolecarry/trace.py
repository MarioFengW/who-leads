"""Trace and render episodes on the training distribution, decision by decision.

`run` puts subjects (geo, comply, zero or checkpoints) in the learner seat of `CarryEpisode` with a
pool partner on the training banks, exactly as in training (optionally from an advanced start, as
the reverse start curriculum draws it). Episode k uses the same scene, seat and partner seed for
every subject, so subjects can be compared pair by pair. For every episode it saves a trace
(`<out>/<subject>/ep<k>.npz`: per decision time, bar pose, route distance to the goal, speed, the
learner's action and world command, the partner's command, both wrist forces, reward, contacts) and
the env replay (`.replay.json`), and prints a summary with the timeout / collision anatomy.

`render` draws one traced episode as an MP4: a top-down view (scene, goal disk, bar trail, both
robots, the learner's and the partner's commands, the learner's wrist force) beside time series
(route distance, speed with the success speed, wrist forces with the detach force, actions).

    uv run --extra rolecarry python scripts/rolecarry/trace.py run \
        --subjects geo runs/rolecarry/E_rep3_rev/final.pt --pool passive --skip 0.8 --n 48 \
        --out results/rolecarry/diag/F_trace/skip08
    uv run --extra rolecarry --group dev python scripts/rolecarry/trace.py render \
        results/rolecarry/diag/F_trace/skip08/E_rep3_rev/ep0003.npz
"""

from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import os
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts/rolecarry"))

from who_leads.envs.tidycarry import Params  # noqa: E402
from who_leads.rolecarry.bank import SceneBank, bank_name  # noqa: E402
from who_leads.rolecarry.curriculum import advanced_start  # noqa: E402
from who_leads.rolecarry.partners import FAM_NAMES, RolePartner  # noqa: E402
from who_leads.rolecarry.runner import CarryEpisode  # noqa: E402

TASKS = ("T1", "T4", "T8")


def subject_name(s: str) -> str:
    return Path(s).parent.name if s.endswith(".pt") else s


def run_one(job: dict) -> dict:
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    import torch

    torch.set_num_threads(1)
    from diagnose import fail_kind, make_subject

    from who_leads.envs.tidycarry.replay import make_replay

    k, seed = job["k"], job["seed"]
    params = Params()
    rng = np.random.default_rng([seed, k])
    task = TASKS[k % 3]
    bank = SceneBank(REPO / "cache/rolecarry/banks" / bank_name(task, "eval", 0, 512))
    i = int(rng.integers(len(bank)))
    scene, routes = bank.scenes[i], bank.routes(i)
    skip = 0.0
    if job["skip"] > 0:
        scene, skip = advanced_start(scene, routes, job["skip"], params, 1.5)
    seat = int(rng.integers(2))
    partner = RolePartner(
        np.random.default_rng([seed, k, 2]), params, pool=job["pool"], p_dead_end=0.0
    )
    ep = CarryEpisode(partner, params, record=True)
    ep.reset(scene, routes, seat)
    subj = make_subject(job["subject"], params, job["stochastic"], job.get("raw_mean", False))
    if hasattr(subj, "actor") and job.get("std_scale", 1.0) != 1.0:
        with torch.no_grad():  # sample with a scaled exploration noise
            subj.actor.log_std += float(np.log(job["std_scale"]))
    if job["stochastic"]:
        torch.manual_seed(seed * 1000 + k)
    subj.reset(scene)
    cols = {
        c: []
        for c in (
            "t",
            "bar",
            "yaw",
            "dist",
            "edist",
            "speed",
            "a",
            "a_world",
            "p_cmd",
            "f_own",
            "f_partner",
            "f_own_xy",
            "rew",
            "bumped",
            "fam",
            "lead",
        )
    }
    goal = np.asarray(scene.goal, float)
    fams = Counter()
    while True:
        a = np.clip(np.asarray(subj.act(ep.view), float), -1, 1)
        _, r, term, trunc, info = ep.step(a)
        raw = ep.env.raw_state()
        bar = np.asarray(raw["bar_pos"][:2], float)
        w = raw["wrench"]
        cols["t"].append(raw["time"])
        cols["bar"].append(bar)
        cols["yaw"].append(math.atan2(raw["bar_mat"][1, 0], raw["bar_mat"][0, 0]))
        cols["dist"].append(routes.value(bar, 0))
        cols["edist"].append(float(np.hypot(*(bar - goal))))
        cols["speed"].append(float(np.hypot(*raw["bar_vel"][:2])))
        cols["a"].append(a)
        cols["a_world"].append(info["learner_world_cmd"])
        cols["p_cmd"].append(np.asarray(info["partner_world_cmd"], float))
        cols["f_own"].append(float(np.linalg.norm(w[seat, :3])))
        cols["f_partner"].append(float(np.linalg.norm(w[1 - seat, :3])))
        cols["f_own_xy"].append(np.asarray(w[seat, :2], float))
        cols["rew"].append(r)
        cols["bumped"].append(bool(info["bumped"]))
        cols["fam"].append(partner.fam)
        cols["lead"].append(bool(info["partner_leading"]))
        fams[FAM_NAMES[partner.fam]] += 1
        if term or trunc:
            break
    arr = {c: np.asarray(v) for c, v in cols.items()}
    summ = ep.episode_summary(info)
    summ.update(
        k=k,
        bank_index=i,
        start_skip=skip,
        kind=fail_kind(info, seat),
        fam0=fams.most_common(1)[0][0],
        subject=subject_name(job["subject"]),
        d0=float(arr["dist"][0]),
        return_=float(summ.pop("return")),
    )
    summ.update(anatomy(arr, params))
    out = Path(job["out"]) / subject_name(job["subject"])
    out.mkdir(parents=True, exist_ok=True)
    meta = {k2: (v.item() if hasattr(v, "item") else v) for k2, v in summ.items()}
    np.savez_compressed(out / f"ep{k:04d}.npz", meta=json.dumps(meta), **arr)
    replay = make_replay(ep.env, ("learner", "partner") if seat == 0 else ("partner", "learner"))
    replay["frames"] = replay["frames"][::2]  # one frame per decision is enough to draw
    (out / f"ep{k:04d}.replay.json").write_text(json.dumps(replay))
    return meta


def anatomy(arr: dict, params: Params) -> dict:
    """Where the episode was spent: near the goal (inside 0.25 / 1 m), still, pushing."""
    d, v, t = arr["dist"], arr["speed"], arr["t"]
    dt = params.decision_dt
    near = arr["edist"] < params.success_radius
    still = v < params.success_speed
    # longest run inside the success radius and still (the success rule needs 2 s)
    best = run = 0
    for ok in near & still:
        run = run + 1 if ok else 0
        best = max(best, run)
    a = arr["a"]
    aw = arr["a_world"]
    flips = np.sum(np.sum(aw[1:] * aw[:-1], axis=1) < 0) / max(len(aw) - 1, 1)
    return dict(
        d_end=float(d[-1]),
        d_min=float(d.min()),
        e_end=float(arr["edist"][-1]),
        e_min=float(arr["edist"].min()),
        t_reach=float(t[np.argmax(near)]) if near.any() else math.nan,
        s_in_radius=float(near.sum() * dt),
        s_in_radius_still=float((near & still).sum() * dt),
        best_hold_s=float(best * dt),
        s_still_far=float((still & (arr["edist"] > 1.0)).sum() * dt),
        mean_speed=float(v.mean()),
        mean_speed_in_radius=float(v[near].mean()) if near.any() else math.nan,
        mean_abs_a=[round(float(x), 3) for x in np.abs(a).mean(0)],
        sat_frac=float((np.abs(a) > 0.98).mean()),
        cmd_flip_rate=float(flips),
        f_own_mean=float(arr["f_own"].mean()),
        f_own_max=float(arr["f_own"].max()),
        f_partner_max=float(arr["f_partner"].max()),
        progress_m=float(d[0] - d[-1]),
    )


def cmd_run(a) -> None:
    jobs = [
        dict(
            subject=s,
            pool=a.pool,
            skip=a.skip,
            stochastic=a.stochastic,
            std_scale=a.std_scale,
            raw_mean=a.raw_mean,
            k=k,
            seed=a.seed,
            out=a.out,
        )
        for s in a.subjects
        for k in range(a.n)
    ]
    ctx = mp.get_context("forkserver")
    with ProcessPoolExecutor(a.workers, mp_context=ctx) as ex:
        metas = list(ex.map(run_one, jobs))
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / "episodes.json").write_text(json.dumps(metas, indent=1))
    for s in a.subjects:
        name = subject_name(s)
        report(name, [m for m in metas if m["subject"] == name])


def report(name: str, ms: list[dict]) -> None:
    n = len(ms)
    oc = Counter(m["outcome"] for m in ms)
    print(f"== {name}  n={n}  " + "  ".join(f"{k} {v / n:.2f}" for k, v in sorted(oc.items())))
    print("   kinds", dict(Counter(m["kind"] for m in ms if not m["success"]).most_common(6)))
    for out in sorted(oc):
        g = [m for m in ms if m["outcome"] == out]

        def mean(key, g=g):
            v = [m[key] for m in g if m[key] == m[key]]
            return round(float(np.mean(v)), 2) if v else None

        print(
            f"   {out:9s} n={len(g):3d} t={mean('time')} d0={mean('d0')} d_end={mean('d_end')}"
            f" e_end={mean('e_end')} e_min={mean('e_min')} reach_frac="
            f"{np.mean([m['t_reach'] == m['t_reach'] for m in g]):.2f} in_r={mean('s_in_radius')}"
            f"s still_in_r={mean('s_in_radius_still')}s hold={mean('best_hold_s')}s"
            f" v_in_r={mean('mean_speed_in_radius')} still_far={mean('s_still_far')}s"
            f" v={mean('mean_speed')} flip={mean('cmd_flip_rate')} sat={mean('sat_frac')}"
            f" f_max={mean('f_own_max')}"
        )


# ---------------------------------------------------------------------------------------- render


def cmd_render(a) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FFMpegWriter
    from matplotlib.patches import Circle, Polygon, Rectangle

    from who_leads.envs.tidycarry.replay import _box, _quat_yaw, load_replay
    from who_leads.envs.tidycarry.scene import Scene

    path = Path(a.npz)
    z = np.load(path)
    meta = json.loads(str(z["meta"]))
    rp = load_replay(path.with_suffix(".replay.json"))
    scene = Scene.from_json(rp["scene"])
    frames = rp["frames"][1:]  # frame 0 is the reset
    p = Params()
    seat = meta["seat"]
    T = len(z["t"])
    W, H = scene.arena
    fig = plt.figure(figsize=(13, 6.6))
    gs = fig.add_gridspec(4, 2, width_ratios=(1.15, 1), hspace=0.35)
    ax = fig.add_subplot(gs[:, 0])
    axd, axv, axf, axa = (fig.add_subplot(gs[r, 1]) for r in range(4))

    def draw(shape, color):
        if shape.type == "cylinder":
            ax.add_patch(Circle(shape.center, shape.radius, color=color))
        else:
            ax.add_patch(Polygon(_box(shape.center, shape.half, shape.yaw), color=color))

    ax.add_patch(Rectangle((0, 0), W, H, fill=False, lw=2, ec="k"))
    for s in scene.walls:
        draw(s, "0.35")
    for s in scene.obstacles:
        draw(s, "0.6")
    ax.add_patch(Circle(scene.goal, p.success_radius, color="green", alpha=0.25))
    ax.plot(*scene.start_center, "kx", ms=8)
    bar = z["bar"]
    ax.plot(bar[:, 0], bar[:, 1], "-", color="tab:red", lw=0.8, alpha=0.35)
    ax.set_xlim(-0.3, W + 0.3)
    ax.set_ylim(-0.3, H + 0.3)
    ax.set_aspect("equal")
    (trail,) = ax.plot([], [], "-", color="tab:red", lw=1.8)
    (bar_ln,) = ax.plot([], [], "-", color="tab:red", lw=4, solid_capstyle="round")
    half_base = (p.base_length / 2, p.base_width / 2)
    robots = [Polygon(np.zeros((4, 2)), color=c, alpha=0.85) for c in ("tab:blue", "tab:orange")]
    for r in robots:
        ax.add_patch(r)
    q_l = ax.quiver(
        [0], [0], [0], [0], color="tab:blue", scale=1, scale_units="xy", angles="xy", width=0.006
    )
    q_p = ax.quiver(
        [0], [0], [0], [0], color="tab:orange", scale=1, scale_units="xy", angles="xy", width=0.006
    )
    q_f = ax.quiver(
        [0], [0], [0], [0], color="crimson", scale=1, scale_units="xy", angles="xy", width=0.004
    )
    txt = ax.text(
        0.01,
        0.99,
        "",
        transform=ax.transAxes,
        va="top",
        fontsize=8,
        family="monospace",
        bbox=dict(fc="white", alpha=0.8, lw=0),
    )
    ax.set_title(
        f"{meta['subject']}  {meta['task']} bank {meta['bank_index']}  skip "
        f"{meta['start_skip']:.2f}  partner {meta['fam0']}  -> {meta['kind']} at "
        f"{meta['time']:.1f} s\nblue = learner (arrow: its command), orange = partner "
        "(arrow: command), red arrow = learner wrist force / 22 N",
        fontsize=8,
    )
    t = z["t"]
    axd.plot(t, z["dist"], lw=1, label="route dist")
    axd.plot(t, z["edist"], lw=1, label="straight dist")
    axd.axhline(p.success_radius, color="g", lw=0.8, ls="--")
    axd.set_ylabel("to goal (m)", fontsize=8)
    axd.legend(fontsize=7, loc="upper right")
    axv.plot(t, z["speed"], lw=1, color="k")
    axv.axhline(p.success_speed, color="g", lw=0.8, ls="--")
    axv.set_ylabel("bar speed", fontsize=8)
    axf.plot(t, z["f_own"], lw=1, color="tab:blue", label="learner")
    axf.plot(t, z["f_partner"], lw=1, color="tab:orange", label="partner")
    axf.axhline(p.detach_force, color="r", lw=0.8, ls="--")
    axf.set_ylabel("wrist |F| (N)", fontsize=8)
    axf.legend(fontsize=7, loc="upper right")
    for c, lab in zip(range(3), ("a0 (toward partner)", "a1 (left)", "a2 (turn)"), strict=True):
        axa.plot(t, z["a"][:, c], lw=0.7, label=lab)
    axa.set_ylim(-1.05, 1.05)
    axa.set_ylabel("action", fontsize=8)
    axa.set_xlabel("t (s)", fontsize=8)
    axa.legend(fontsize=6, loc="upper right", ncol=3)
    cursors = [x.axvline(0, color="m", lw=1) for x in (axd, axv, axf, axa)]
    for x in (axd, axv, axf, axa):
        x.tick_params(labelsize=7)
    arrow = 0.8  # m per unit command

    def update(n):
        f = frames[min(n, len(frames) - 1)]
        yaw = _quat_yaw(f["bar"]["quat"])
        (x, y) = f["bar"]["pos"][:2]
        d = (p.bar_length / 2 * math.cos(yaw), p.bar_length / 2 * math.sin(yaw))
        bar_ln.set_data([x - d[0], x + d[0]], [y - d[1], y + d[1]])
        trail.set_data(bar[: n + 1, 0], bar[: n + 1, 1])
        for i, r in enumerate(f["robots"]):
            who = 0 if i == seat else 1  # 0 learner, 1 partner
            robots[who].set_xy(_box((r["x"], r["y"]), half_base, r["yaw"]))
        aw, pc = z["a_world"][n], z["p_cmd"][n]
        q_l.set_offsets([[x, y]])
        q_l.set_UVC([aw[0] * arrow], [aw[1] * arrow])
        q_p.set_offsets([[x, y]])
        q_p.set_UVC([pc[0] * arrow], [pc[1] * arrow])
        own = f["robots"][seat]
        fx, fy = z["f_own_xy"][n] / p.detach_force
        q_f.set_offsets([[own["x"], own["y"]]])
        q_f.set_UVC([fx], [fy])
        txt.set_text(
            f"t {t[n]:5.2f}s  route {z['dist'][n]:4.2f} m  |bar-goal| {z['edist'][n]:4.2f}"
            f" m\nv {z['speed'][n]:4.2f} m/s  F {z['f_own'][n]:4.1f}/"
            f"{z['f_partner'][n]:4.1f}"
            f" N  a ({z['a'][n][0]:+.2f} {z['a'][n][1]:+.2f} {z['a'][n][2]:+.2f})"
            f"{'  CONTACT' if z['bumped'][n] else ''}"
        )
        for c in cursors:
            c.set_xdata([t[n], t[n]])
        return []

    out = Path(a.out) if a.out else path.with_suffix(".mp4")
    writer = FFMpegWriter(fps=a.fps, bitrate=1800)
    with writer.saving(fig, str(out), dpi=a.dpi):
        for n in range(0, T, a.every):
            update(n)
            writer.grab_frame()
        update(T - 1)
        for _ in range(a.fps):  # hold the last frame 1 s
            writer.grab_frame()
    plt.close(fig)
    print("saved", out)


def main(argv=None) -> None:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--subjects", nargs="+", required=True)
    r.add_argument("--pool", default="passive")
    r.add_argument("--skip", type=float, default=0.0, help="advanced start (route fraction done)")
    r.add_argument("--n", type=int, default=48)
    r.add_argument("--seed", type=int, default=5)
    r.add_argument("--stochastic", action="store_true")
    r.add_argument("--std-scale", type=float, default=1.0, help="with --stochastic: scale std")
    r.add_argument(
        "--raw-mean", action="store_true", help="deterministic clip(mu), not E[clip(sample)]"
    )
    r.add_argument("--workers", type=int, default=12)
    r.add_argument("--out", required=True)
    s = sub.add_parser("render")
    s.add_argument("npz")
    s.add_argument("--out", default=None)
    s.add_argument("--every", type=int, default=2, help="decisions per video frame")
    s.add_argument("--fps", type=int, default=25)
    s.add_argument("--dpi", type=int, default=90)
    a = p.parse_args(argv)
    cmd_run(a) if a.cmd == "run" else cmd_render(a)


if __name__ == "__main__":
    main()
