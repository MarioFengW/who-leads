"""next_teach.py: can a robot's own network learn to steer round what it sees, when it is shown how?
(t148-next research tool.) Two commands.

  gen OUT.npz --kinds T8e:0.5,T4e:0.3,T1e:0.2 --trips N --seed0 S [--known-range 4] [--noise 0.15]
      The planner pair of next_ref drives training scenes (training seeds, never a held-out key).
      Per decision and robot it stores what the robot itself would see (train_ppo's observation
      plus time left, 94 numbers) and the action the teacher asks of that robot:
          the planned bar twist, mixed with "go where the bar pulls" by a compliance C (the firm
          scripted partner's rule, partners.py), plus the term that keeps the base square to the
          bar.
      With --driver MODEL.zip a learner drives (a share of) the trips and the teacher only
      labels them: the states the learner itself gets into, with what the teacher would do there.
      So that the record holds states off the perfect path and wrists under load, the action
      that is executed is the teacher's plus slow random drift (--noise: a shared push on the
      bar twist, as a share of full speed; --noise-own: a small part per robot); the stored
      label is the teacher's own.

  fit OUT_DIR --template MODEL.zip --data A.npz B.npz ... [--init template|fresh] [--epochs E]
      Fits the template's policy network (the same 256,256 network a robot uses, same inputs) to
      the stored actions by regression, and saves it as an ordinary model folder (model.zip,
      vecnormalize.pkl, cmd.txt) that cross_eval, next_diag and train_ppo --init-from can load.
      --init fresh: new weights and an input normalizer from the data (--norm template keeps
      the template's normalizer); --init template: start from the template's weights and keep
      its normalizer.
"""

from __future__ import annotations

import argparse
import json
import math
import pickle
import shutil
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "src"))

TEACH_C = 0.2  # compliance of the teacher (firm scripted partners draw 0 - 0.3)
FOLLOW_FORCE = 8.0  # N (partners.py)
TWIST_GAIN = 1.0  # base square to the bar


def teacher_actions(env, tw, c: float = TEACH_C) -> np.ndarray:
    """(2, 3) actions: each robot's own (forward, left, turn) for the planned world twist `tw`,
    with compliance c to its own felt force and the twist-undo term."""
    raw, p = env.raw_state(), env.params
    bar_yaw = float(env.bar_yaw())
    bar_v = np.asarray(raw["bar_vel"][:2], float)
    bar_w = float(raw["bar_angvel_world"][2])
    out = np.zeros((2, 3), np.float32)
    for i in range(2):
        felt = -np.asarray(raw["wrench_sensed"][i][:2], float)
        v = (1 - c) * np.asarray(tw[:2]) + c * (bar_v + felt / FOLLOW_FORCE * p.max_speed)
        th = bar_yaw + (math.pi if i == 1 else 0.0)
        twist = (float(raw["robot_pose"][i][2]) - th + math.pi) % (2 * math.pi) - math.pi
        turn = ((1 - c) * tw[2] + c * bar_w) / p.yaw_rate_cap - TWIST_GAIN * twist
        cs, sn = math.cos(th), math.sin(th)
        out[i] = ((v[0] * cs + v[1] * sn) / p.max_speed, (-v[0] * sn + v[1] * cs) / p.max_speed,
                  turn)
    return np.clip(out, -1.0, 1.0)


def gen(a) -> None:
    import next_ref
    from lanes import _obs, set_route_hint
    from scenes import make_scene, parse_scenes, task_of

    from who_leads.envs.tidycarry.env import TidyCarryEnv
    from who_leads.envs.tidycarry.params import Params
    from who_leads.envs.tidycarry.scene import TEST_SEED_BASE

    kinds, probs = parse_scenes(a.kinds)
    params = Params()  # the spec robot (contact ends the trip, noise on, 4 m view)
    env = TidyCarryEnv("T1", params)
    rng = np.random.default_rng([4242, a.seed0])
    driver = None
    if a.driver:
        import torch
        from lanes import load_partner

        torch.set_num_threads(1)
        driver = load_partner(a.driver)[:2]
    margins = [float(x) for x in a.margins.split(",")]
    follow = None
    if a.follow:  # the Follower: its command depends on the bar's state, which a learner sees
        look, dv = (float(x) for x in a.follow.split(","))
        follow = {"look": look, "dv": dv}
    X, Y, stats = [], [], {"trips": 0, "success": 0, "no_route": 0, "outcomes": {}}
    t0 = time.time()
    while stats["trips"] < a.trips:
        kind = kinds[rng.choice(len(kinds), p=probs)]
        seed = int(rng.integers(0, TEST_SEED_BASE))
        sc = make_scene(kind, seed, params)
        env.task = task_of(kind)
        obs, info = env.reset(scene=sc)
        set_route_hint(env, sc, a.route_hint)  # > 0: the learner's goal channels show its route
        learner = driver is not None and rng.random() < a.driver_share
        known = a.known_range if a.known_range > 0 else None
        pilot = next_ref.Pilot(sc, params, margins, known, v_max=a.v_max, wait=a.wait,
                               replan_lag=0.35 if learner else None, follow=follow)
        drift, own, p = np.zeros(3), np.zeros((2, 3)), params
        xs, ys = [], []
        k = math.sqrt(2 * 0.04 / 0.8)
        while True:
            tw = pilot.twist(env)
            if pilot.stuck and pilot.plans == 1:  # no route at the start: not a lesson
                break
            act = teacher_actions(env, tw, a.compliance)
            o = _obs(env, obs)
            xs.append(o.copy())
            ys.append(act.copy())
            if learner:  # the learner drives; the stored label is still the teacher's
                run = driver[0].predict(driver[1].normalize_obs(o), deterministic=True)[0]
                run = run + a.driver_noise * rng.normal(size=(2, 3))
            else:
                # slow random drift on what is executed: mostly a shared push on the bar twist
                # (the pair wanders off the path together), a small part per robot (loaded wrists)
                drift += -drift * 0.04 / 0.8 + a.noise * k * rng.normal(size=3) * np.array(
                    (p.max_speed, p.max_speed, 0.3 * p.yaw_rate_cap))
                own += -own * 0.04 / 0.8 + a.noise_own * k * rng.normal(size=(2, 3))
                far = float(np.hypot(*(np.asarray(sc.goal)[:2] - env.raw_state()["bar_pos"][:2])))
                fade = min(1.0, max(0.0, far - 0.5))  # none near the goal: the pair can settle
                run = teacher_actions(env, np.asarray(tw) + fade * drift, a.compliance) \
                    + fade * own
            obs, _, term, trunc, info = env.step(np.clip(run, -1.0, 1.0).astype(np.float32))
            if term or trunc:
                break
        if not xs:
            stats["no_route"] += 1
            continue
        stats["trips"] += 1
        o = info["outcome"]
        who = "learner" if learner else "teacher"
        stats["outcomes"][f"{who} {o}"] = stats["outcomes"].get(f"{who} {o}", 0) + 1
        stats["success"] += o == "success"
        if True:  # every trip: the label is the teacher's own wish in that state
            X.append(np.concatenate(xs))
            Y.append(np.concatenate(ys))
        if stats["trips"] % 20 == 0:
            print(stats, round(time.time() - t0), "s", flush=True)
    np.savez_compressed(a.out, x=np.concatenate(X).astype(np.float32),
                        y=np.concatenate(Y).astype(np.float32), stats=json.dumps(stats))
    print("saved", a.out, sum(len(x) for x in X), "rows", stats, flush=True)


def fit(a) -> None:
    import torch
    from stable_baselines3 import PPO

    torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed)
    xs, ys = [], []
    for f in a.data:
        d = np.load(f)
        xs.append(d["x"])
        ys.append(d["y"])
    x, y = np.concatenate(xs), np.concatenate(ys)
    print("rows", len(x), "inputs", x.shape[1], flush=True)
    tp = Path(a.template)
    tdir = tp.parent if tp.name == "model.zip" else tp.parent.parent
    vn = tp.with_name("vecnormalize.pkl") if tp.name == "model.zip" else tp.with_name(
        tp.name.replace("model_", "vecnormalize_")).with_suffix(".pkl")
    model = PPO.load(str(tp), device="cpu")
    with open(vn, "rb") as fh:
        norm = pickle.load(fh)
    pol = model.policy
    if x.shape[1] != pol.observation_space.shape[0]:
        raise SystemExit(f"data has {x.shape[1]} inputs, the template "
                         f"{pol.observation_space.shape}")
    if a.init == "fresh":
        if a.norm == "data":
            norm.obs_rms.mean = x.mean(0).astype(np.float64)
            norm.obs_rms.var = x.var(0).astype(np.float64) + 1e-6
            norm.obs_rms.count = float(len(x))
        for m in list(pol.mlp_extractor.policy_net) + [pol.action_net]:
            if hasattr(m, "reset_parameters"):
                m.reset_parameters()
    xn = np.clip((x - norm.obs_rms.mean) / np.sqrt(norm.obs_rms.var + norm.epsilon),
                 -norm.clip_obs, norm.clip_obs).astype(np.float32)
    n = len(xn)
    idx = np.random.default_rng(a.seed).permutation(n)
    hold = idx[: max(1000, n // 50)]
    train = idx[len(hold):]
    X, Y = torch.from_numpy(xn), torch.from_numpy(y)
    params = list(pol.mlp_extractor.policy_net.parameters()) + list(pol.action_net.parameters())
    opt = torch.optim.Adam(params, lr=a.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, a.epochs * math.ceil(len(train) / a.batch))

    def mean_action(obs):
        return pol.action_net(pol.mlp_extractor.forward_actor(pol.extract_features(obs)))

    t0 = time.time()
    for ep in range(a.epochs):
        perm = torch.from_numpy(np.random.default_rng([a.seed, ep]).permutation(train))
        tot = 0.0
        for b in range(0, len(perm), a.batch):
            j = perm[b:b + a.batch]
            loss = torch.nn.functional.smooth_l1_loss(mean_action(X[j]), Y[j], beta=0.1)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            tot += float(loss) * len(j)
        with torch.no_grad():
            hv = torch.from_numpy(hold)
            err = (mean_action(X[hv]) - Y[hv]).abs().mean(0)
        print(f"epoch {ep} train {tot / len(perm):.5f} held-out mean |error| per action "
              f"{[round(float(e), 4) for e in err]} {round(time.time() - t0)} s", flush=True)
    with torch.no_grad():
        pol.log_std.fill_(math.log(a.std))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    model.save(str(out / "model.zip"))
    for name in ("venv", "class_attributes", "returns"):  # dropped on load, wanted by the dump
        if name not in norm.__dict__:
            setattr(norm, name, None)
    with open(out / "vecnormalize.pkl", "wb") as fh:
        pickle.dump(norm, fh)
    for name in ("cmd.txt", "lineage.json"):
        if (tdir / name).exists():
            shutil.copy(tdir / name, out / name)
    if a.route_hint > 0 and (out / "cmd.txt").exists():  # evaluators read the hint from cmd.txt
        head, cfg = (out / "cmd.txt").read_text().split("\n", 1)
        cfg = json.loads(cfg)
        cfg["route_hint"] = a.route_hint
        (out / "cmd.txt").write_text(head + "\n" + json.dumps(cfg))
    (out / "next_teach.json").write_text(json.dumps(
        {k: (v if not isinstance(v, Path) else str(v)) for k, v in vars(a).items() if k != "fn"}))
    print("saved", out, flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(required=True)
    g = sub.add_parser("gen")
    g.add_argument("out")
    g.add_argument("--kinds", default="T8e:0.5,T4e:0.3,T1e:0.2")
    g.add_argument("--trips", type=int, default=100)
    g.add_argument("--seed0", type=int, default=0)
    g.add_argument("--known-range", type=float, default=4.0)
    g.add_argument("--noise", type=float, default=0.25)
    g.add_argument("--noise-own", type=float, default=0.02)
    g.add_argument("--v-max", type=float, default=0.42,
                   help="planned speed; the rest up to full speed is the room to correct drift")
    g.add_argument("--wait", type=float, default=0.25,
                   help="m off the path at which the planner's reference point stands still")
    g.add_argument("--compliance", type=float, default=TEACH_C)
    g.add_argument("--margins", default="0.25,0.15,0.10,0.05")
    g.add_argument("--follow", default="0.5,5",
                   help="LOOK,DV of next_ref.Follower; empty = the clocked Tracker")
    g.add_argument("--route-hint", type=float, default=0.0,
                   help="D > 0: the inputs carry each robot's own route hint (train_ppo --route-hint)")
    g.add_argument("--driver", default="", help="model.zip of a learner that drives some trips")
    g.add_argument("--driver-share", type=float, default=1.0)
    g.add_argument("--driver-noise", type=float, default=0.05)
    g.set_defaults(fn=gen)
    f = sub.add_parser("fit")
    f.add_argument("out")
    f.add_argument("--template", required=True)
    f.add_argument("--data", nargs="+", required=True)
    f.add_argument("--init", default="fresh", choices=("fresh", "template"))
    f.add_argument("--norm", default="data", choices=("data", "template"),
                   help="with --init fresh: input normalizer from the data, or the template's "
                        "(then the template's value network still reads inputs it knows)")
    f.add_argument("--route-hint", type=float, default=0.0,
                   help="D of gen --route-hint: written into cmd.txt so evaluators give the hint")
    f.add_argument("--epochs", type=int, default=8)
    f.add_argument("--batch", type=int, default=4096)
    f.add_argument("--lr", type=float, default=1e-3)
    f.add_argument("--std", type=float, default=0.3)
    f.add_argument("--threads", type=int, default=8)
    f.add_argument("--seed", type=int, default=0)
    f.set_defaults(fn=fit)
    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
