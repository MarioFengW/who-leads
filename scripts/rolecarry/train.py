"""PPO for the rolecarry agent on TidyCarry (port of zsc-carry's scripts/train_g5b.py, v7 recipe).

What it trains: one actor that can sit in either seat, against the scripted role-map partner pool
(rolecarry.partners.RolePartner), with
  * the rolecarry observation (reference observation + own-force history + force traces;
    features.py),
  * a partner-role head (a, e) trained with BCE on the partner's true role (--role-aux-coef),
  * a centralised critic that also sees the partner's privileged state and last command
    (runner.g_dim),
  * the rolecarry reward (runner.py: intent-consistent progress, success, failures, strain, yield,
    against, role tug).
Environments run on CPU worker processes (vec.py); the networks on --device.

Before the first run, build the scene banks (once, a few minutes on 16 cores):
    uv run --extra rolecarry python scripts/rolecarry/build_banks.py --tasks T1 T4 T8 --n 512

Example (the 2D v7 recipe re-timed; every number in docs/rolecarry/RECIPE.md):
    uv run --extra rolecarry python scripts/rolecarry/train.py --name R1_s1 --seed 1 --workers 16 \
        --envs-per-worker 16 --seg 128 --total-steps 100e6 --device cuda

Outputs in --out/--name: config.json, log.csv (one row per iteration), ckpt_NNNN.pt every
--ckpt-every iterations, latest.pt (atomic, for --resume), final.pt, status.json. A file named STOP
in the run folder makes it save latest.pt and exit.
"""

from __future__ import annotations

import argparse
import csv
import getpass
import json
import os
import socket
import time
from dataclasses import fields
from pathlib import Path

import numpy as np
import torch
from torch import nn

from who_leads.rolecarry.bank import bank_name
from who_leads.rolecarry.features import FeatureConfig
from who_leads.rolecarry.policy import ACT_DIM, Actor, Critic, save_checkpoint
from who_leads.rolecarry.runner import RewardConfig, g_dim
from who_leads.rolecarry.vec import VecCarry, WorkerConfig

REPO = Path(__file__).resolve().parents[2]


def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--name", required=True)
    p.add_argument("--out", default=str(REPO / "runs" / "rolecarry"))
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cpu")
    p.add_argument("--threads", type=int, default=2, help="torch threads in the main process")
    # scenes
    p.add_argument("--tasks", default="T1:1,T4:1,T8:1", help="task:weight,... (banks must exist)")
    p.add_argument("--bank-root", default=str(REPO / "cache" / "rolecarry" / "banks"))
    p.add_argument("--bank-n", type=int, default=512)
    p.add_argument("--bank-layout", default="eval", choices=["eval", "train"])
    p.add_argument("--bank-seed0", type=int, default=0)
    # environment rules during training (evaluation always uses the spec defaults)
    p.add_argument(
        "--soft-contacts",
        action="store_true",
        help="collisions are recorded, not fatal (Params(contact_ends_episode=False))",
    )
    # rollout / PPO
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--envs-per-worker", type=int, default=16)
    p.add_argument("--seg", type=int, default=128)
    p.add_argument("--total-steps", type=float, default=100e6)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument(
        "--gamma", type=float, default=0.998, help="2D 0.995 per 0.1 s -> 0.998 per 0.04 s"
    )
    p.add_argument("--lam", type=float, default=0.98, help="2D 0.95 per 0.1 s -> 0.98 per 0.04 s")
    p.add_argument(
        "--action-repeat",
        type=int,
        default=1,
        help="hold each learner action for k decisions (gamma and lam stay per decision: PPO uses "
        "gamma^k and lam^k per action; --total-steps and env_steps count decisions)",
    )
    p.add_argument(
        "--start-curriculum",
        default=None,
        help="reverse start curriculum (curriculum.StartCurriculum kwargs as JSON, '{}' = "
        "defaults); off by default",
    )
    p.add_argument("--clip", type=float, default=0.2)
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--minibatches", type=int, default=8)
    p.add_argument("--ent-coef", type=float, default=0.0)
    p.add_argument("--vf-coef", type=float, default=0.5)
    p.add_argument("--max-grad-norm", type=float, default=1.0)
    p.add_argument("--hidden", type=int, default=256)
    p.add_argument("--mu-penalty", type=float, default=1.0, help="coef * mean(relu(|mu| - 1)^2)")
    p.add_argument("--min-std", type=float, default=0.1)
    p.add_argument(
        "--std-anneal",
        default=None,
        help="FROM,TO: cap the action std, log-linear from FROM to TO over --total-steps (the "
        "learner then has to do without its exploration noise by the end)",
    )
    p.add_argument("--role-aux-coef", type=float, default=0.2)
    p.add_argument(
        "--no-priv", action="store_true", help="critic without the partner's privileged state"
    )
    p.add_argument(
        "--critic-goal",
        action="store_true",
        help="critic also sees the bar centre to the goal and the success hold time (runner.g_dim)",
    )
    p.add_argument("--ckpt-every", type=int, default=25)
    p.add_argument("--latest-every", type=int, default=5)
    p.add_argument("--resume", default=None, help="a latest.pt / ckpt of this run")
    p.add_argument(
        "--init", default=None, help="start from another run's checkpoint (actor + critic only)"
    )
    p.add_argument(
        "--init-std",
        type=float,
        default=None,
        help="with --init: reset the policy std to this value (then capped by --std-anneal); "
        "default keeps the checkpoint's std (PLAN Dec 21 04:40)",
    )
    # partner pool
    p.add_argument("--p-single", type=float, default=0.2)
    p.add_argument("--p-redraw-dec", type=float, default=0.5)
    p.add_argument("--p-mind", type=float, default=0.25)
    p.add_argument(
        "--p-dead-end",
        type=float,
        default=0.0,
        help="2D v7b fix: share of episodes whose partner turns passive for good (off by default)",
    )
    p.add_argument(
        "--p-takeover",
        type=float,
        default=0.5,
        help="share of passive partners that take the lead after 5-25 s (0 = no rescue)",
    )
    p.add_argument(
        "--p-orient",
        type=float,
        default=0.0,
        help="share of leading segments that orient the bar in open space (PLAN Dec 21 17:31)",
    )
    p.add_argument(
        "--smooth-switch",
        action="store_true",
        help="bumpless D5 mid-episode role switches + post-drag passive + 10%% brake",
    )
    p.add_argument(
        "--p-drag-takeover",
        type=float,
        default=0.0,
        help="share of mid-episode non-leading->leading switches drawing off-forward drag",
    )
    p.add_argument(
        "--drag-stop",
        type=float,
        default=0.0,
        help="a partner's drag ends below this clearance (m) if it leads closer (0 = off, P5G)",
    )
    p.add_argument(
        "--stop-at",
        default=None,
        help="'YYYY-MM-DDTHH:MM' local time: finish then (save final.pt) even if steps remain",
    )
    p.add_argument(
        "--pool",
        default="axis",
        choices=["axis", "binary", "quad", "passive", "leaders"],
        help="partner pool: axis (one authority axis, leaders of varied strength; default), "
        "binary (leaders always at full strength; control), quad (the 2D v7 five families)",
    )
    p.add_argument(
        "--leader-ctl",
        default="v7",
        choices=["v7", "geo"],
        help="how scripted leaders steer (partners.LEADER_CTLS); v7 = all runs before Dec 20 16:05",
    )
    p.add_argument(
        "--role-targets",
        default="a",
        choices=["a", "ae"],
        help="role head targets: a = partner authority only (default), ae = (authority, effort)",
    )
    # observation and reward (defaults = RECIPE.md)
    for f in fields(FeatureConfig):
        p.add_argument(
            "--feat-" + f.name.replace("_", "-"), type=type(f.default), default=f.default
        )
    for f in fields(RewardConfig):
        p.add_argument("--r-" + f.name.replace("_", "-"), type=float, default=f.default)
    return p.parse_args(argv)


def task_weights(spec: str) -> dict[str, float]:
    out = {}
    for item in spec.split(","):
        t, w = item.split(":") if ":" in item else (item, "1")
        out[t] = float(w)
    return out


def write_status(out: Path, state: str, it: int, env_steps: int) -> None:
    st = dict(
        state=state,
        user=getpass.getuser(),
        host=socket.gethostname(),
        pid=os.getpid(),
        iteration=it,
        env_steps=env_steps,
        time=time.strftime("%Y-%m-%d %H:%M:%S"),
    )
    (out / "status.tmp.json").write_text(json.dumps(st) + "\n")
    (out / "status.tmp.json").replace(out / "status.json")


def widen(state: dict, key: str, ck: dict, obs_dim: int) -> dict:
    """--init from a checkpoint with a shorter observation (features appended at its end, e.g.
    --feat-rays): insert zero input columns after the old observation in the first layer, so the
    network starts out computing exactly what it did."""
    old = int(ck["actor"]["obs_dim"])
    if obs_dim == old:
        return state
    if obs_dim < old:
        raise SystemExit(f"--init: checkpoint obs_dim {old} > this run's {obs_dim}")
    w = state[key]
    pad = torch.zeros(w.shape[0], obs_dim - old, dtype=w.dtype, device=w.device)
    return dict(state, **{key: torch.cat((w[:, :old], pad, w[:, old:]), 1)})


def main(argv=None) -> None:
    args = parse_args(argv)
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    dev = torch.device(args.device)
    out = Path(args.out) / args.name
    out.mkdir(parents=True, exist_ok=True)
    fc = FeatureConfig(**{f.name: getattr(args, "feat_" + f.name) for f in fields(FeatureConfig)})
    rc = RewardConfig(**{f.name: getattr(args, "r_" + f.name) for f in fields(RewardConfig)})
    weights = task_weights(args.tasks)
    banks = {}
    for t in weights:
        folder = Path(args.bank_root) / bank_name(t, args.bank_layout, args.bank_seed0, args.bank_n)
        if not (folder / "fields.npy").exists():
            raise SystemExit(
                f"missing scene bank {folder}: run scripts/rolecarry/build_banks.py first"
            )
        banks[t] = str(folder)
    params = {"contact_ends_episode": False} if args.soft_contacts else {}
    wc = WorkerConfig(
        banks=banks,
        task_weights=weights,
        envs_per_worker=args.envs_per_worker,
        seed=args.seed,
        params=params,
        reward=rc.to_dict(),
        features=fc.to_dict(),
        partner=dict(
            p_single=args.p_single,
            p_redraw_dec=args.p_redraw_dec,
            p_mind=args.p_mind,
            p_dead_end=args.p_dead_end,
            p_takeover=args.p_takeover,
            p_orient=args.p_orient,
            smooth_switch=args.smooth_switch,
            p_drag_takeover=args.p_drag_takeover,
            drag_stop=args.drag_stop,
            pool=args.pool,
            leader_ctl=args.leader_ctl,
        ),
        action_repeat=args.action_repeat,
        start_curriculum=json.loads(args.start_curriculum) if args.start_curriculum else None,
        critic_goal=args.critic_goal,
    )
    K = max(1, args.action_repeat)
    gamma, lam = args.gamma**K, args.lam**K  # per learner action
    vec = VecCarry(wc, args.workers)
    N = vec.n
    obs_dim = fc.obs_dim
    n_role = 2 if args.role_targets == "ae" else 1
    gd = g_dim(obs_dim, args.critic_goal)
    actor = Actor(
        obs_dim, ACT_DIM, args.hidden, aux_dim=n_role if args.role_aux_coef > 0 else 0
    ).to(dev)
    critic = Critic(obs_dim if args.no_priv else gd, args.hidden).to(dev)
    params_all = list(actor.parameters()) + list(critic.parameters())
    opt = torch.optim.Adam(params_all, lr=args.lr, eps=1e-5)
    env_steps, it = 0, 0
    if args.init and not args.resume:
        ck = torch.load(args.init, map_location=dev, weights_only=False)
        actor.load_state_dict(widen(ck["actor"]["state_dict"], "mu.0.weight", ck, obs_dim))
        critic.load_state_dict(widen(ck["critic"], "v.0.weight", ck, obs_dim))
        if args.init_std is not None:
            with torch.no_grad():
                actor.log_std.fill_(float(np.log(args.init_std)))

    def std_cap() -> float | None:
        if not args.std_anneal:
            return None
        lo, hi = (float(x) for x in args.std_anneal.split(","))
        frac = min(1.0, env_steps / args.total_steps)
        return float(np.exp((1 - frac) * np.log(lo) + frac * np.log(hi)))

    def clamp_std() -> None:
        with torch.no_grad():
            if args.min_std > 0:
                actor.log_std.clamp_(min=float(np.log(args.min_std)))
            cap = std_cap()
            if cap is not None:
                actor.log_std.clamp_(max=float(np.log(cap)))

    if args.resume:
        ck = torch.load(args.resume, map_location=dev, weights_only=False)
        actor.load_state_dict(ck["actor"]["state_dict"])
        critic.load_state_dict(ck["critic"])
        if "optimizer" in ck:
            opt.load_state_dict(ck["optimizer"])
        env_steps, it = ck["env_steps"], ck["iteration"]
        cur_states = ck.get("curriculum")
        if args.start_curriculum and cur_states and len(cur_states) == args.workers:
            vec.load_curriculum_state(cur_states)  # keep the levels reached before the stop
    clamp_std()  # an --init / --resume std may start above the annealing cap
    cfg = {
        "args": vars(args),
        "features": fc.to_dict(),
        "reward": rc.to_dict(),
        "banks": banks,
        "obs_dim": obs_dim,
        "g_dim": gd,
        "n_envs": N,
    }
    (out / "config.json").write_text(json.dumps(cfg, indent=1))
    log_f = open(out / "log.csv", "a" if args.resume else "w", newline="")
    logger = None
    t_start = time.time()

    def crit_in(g: torch.Tensor) -> torch.Tensor:
        return g[:, :obs_dim] if args.no_priv else g

    obs_np, g_np, role_np = vec.reset()
    write_status(out, "running", it, env_steps)
    ck = None
    try:
        stop_at = (
            time.mktime(time.strptime(args.stop_at.replace("T", " "), "%Y-%m-%d %H:%M"))
            if args.stop_at
            else None
        )
        while env_steps < args.total_steps and (stop_at is None or time.time() < stop_at):
            it += 1
            t0 = time.time()
            S = args.seg
            b_obs = torch.zeros(S, N, obs_dim, device=dev)
            b_g = torch.zeros(S, N, gd, device=dev)
            b_act = torch.zeros(S, N, ACT_DIM, device=dev)
            b_lp = torch.zeros(S, N, device=dev)
            b_rew = torch.zeros(S, N, device=dev)
            b_val = torch.zeros(S, N, device=dev)
            b_done = torch.zeros(S, N, device=dev)
            b_role = torch.zeros(S, N, n_role, device=dev)
            fin: list[dict] = []
            with torch.no_grad():
                for t in range(S):
                    o = torch.as_tensor(obs_np, device=dev)
                    g = torch.as_tensor(g_np, device=dev)
                    d = actor.dist(o)
                    a = d.sample()
                    b_obs[t], b_g[t], b_act[t] = o, g, a
                    b_lp[t] = d.log_prob(a).sum(-1)
                    b_val[t] = critic(crit_in(g))
                    b_role[t] = torch.as_tensor(role_np[:, :n_role], device=dev)
                    obs_np, g_np, role_np, rew, term, trunc, g_fin, summ = vec.step(a.cpu().numpy())
                    r = torch.as_tensor(rew, device=dev)
                    tr = torch.as_tensor(trunc, device=dev)
                    if trunc.any():  # time-out: bootstrap r += gamma V(s_T)
                        vT = critic(crit_in(torch.as_tensor(g_fin, device=dev)))
                        r = torch.where(tr, r + gamma * vT, r)
                    b_rew[t] = r
                    b_done[t] = torch.as_tensor(term | trunc, device=dev).float()
                    fin += summ
                last_v = critic(crit_in(torch.as_tensor(g_np, device=dev)))
            t_roll = time.time() - t0
            adv = torch.zeros(S, N, device=dev)
            nxt_adv = torch.zeros(N, device=dev)
            nxt_val = last_v
            for t in reversed(range(S)):
                nonterm = 1.0 - b_done[t]
                delta = b_rew[t] + gamma * nxt_val * nonterm - b_val[t]
                nxt_adv = delta + gamma * lam * nonterm * nxt_adv
                adv[t] = nxt_adv
                nxt_val = b_val[t]
            ret = adv + b_val
            M = S * N
            f_obs, f_g, f_act = b_obs.reshape(M, -1), b_g.reshape(M, -1), b_act.reshape(M, ACT_DIM)
            f_lp, f_role = b_lp.reshape(M), b_role.reshape(M, n_role)
            f_adv, f_ret = adv.reshape(M), ret.reshape(M)
            f_adv = (f_adv - f_adv.mean()) / (f_adv.std() + 1e-8)
            env_steps += M * K  # decisions
            t1 = time.time()
            mb = M // args.minibatches
            acc = {
                k: 0.0
                for k in (
                    "pl",
                    "vl",
                    "ent",
                    "kl",
                    "clipfrac",
                    "mu_pen",
                    "mu_sat",
                    "role_loss",
                    "role_err_a",
                    "role_err_e",
                )
            }
            n_upd = 0
            for _ in range(args.epochs):
                perm = torch.randperm(M, device=dev)
                for k in range(args.minibatches):
                    idx = perm[k * mb : (k + 1) * mb]
                    d = actor.dist(f_obs[idx])
                    lp = d.log_prob(f_act[idx]).sum(-1)
                    ratio = (lp - f_lp[idx]).exp()
                    a_ = f_adv[idx]
                    pl = -torch.min(
                        ratio * a_, ratio.clamp(1 - args.clip, 1 + args.clip) * a_
                    ).mean()
                    ent = d.entropy().sum(-1).mean()
                    v = critic(crit_in(f_g[idx]))
                    vl = 0.5 * ((v - f_ret[idx]) ** 2).mean()
                    loss = pl + args.vf_coef * vl - args.ent_coef * ent
                    if args.mu_penalty > 0:
                        mu_pen = torch.relu(d.mean.abs() - 1.0).pow(2).sum(-1).mean()
                        loss = loss + args.mu_penalty * mu_pen
                        acc["mu_pen"] += mu_pen.item()
                    if args.role_aux_coef > 0:
                        lg = actor.role_logits(f_obs[idx])
                        rl = nn.functional.binary_cross_entropy_with_logits(lg, f_role[idx])
                        loss = loss + args.role_aux_coef * rl
                        acc["role_loss"] += rl.item()
                        with torch.no_grad():
                            err = (torch.sigmoid(lg) - f_role[idx]).abs().mean(0)
                            acc["role_err_a"] += err[0].item()
                            acc["role_err_e"] += err[-1].item() if n_role > 1 else 0.0
                    opt.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(params_all, args.max_grad_norm)
                    opt.step()
                    clamp_std()
                    with torch.no_grad():
                        acc["mu_sat"] += (d.mean.abs() > 1).float().mean().item()
                        acc["kl"] += ((ratio - 1) - (lp - f_lp[idx])).mean().item()
                        acc["clipfrac"] += ((ratio - 1).abs() > args.clip).float().mean().item()
                    acc["pl"] += pl.item()
                    acc["vl"] += vl.item()
                    acc["ent"] += ent.item()
                    n_upd += 1
            t_upd = time.time() - t1
            row = summarize(fin)
            row = {
                "iter": it,
                "env_steps": env_steps,
                "time": round(time.time() - t_start, 1),
                "t_roll": round(t_roll, 2),
                "t_upd": round(t_upd, 2),
                "fps": round(M * K / (t_roll + t_upd)),
                **row,
                "std": round(actor.log_std.exp().mean().item(), 4),
                **{k: round(v / n_upd, 5) for k, v in acc.items()},
            }
            if logger is None:
                logger = csv.DictWriter(log_f, fieldnames=list(row))
                if log_f.tell() == 0:
                    logger.writeheader()
            logger.writerow(row)
            log_f.flush()
            print(
                f"[{args.name}] it {it} {env_steps / 1e6:.2f}M succ {row['success']:.3f} "
                f"detach {row['detach']:.3f} coll {row['collision']:.3f} tout {row['timeout']:.3f} "
                f"t {row['ep_time']:.1f}s ret {row['ep_return']:.2f} std {row['std']:.3f} "
                f"kl {row['kl']:.4f} "
                f"fps {row['fps']} (roll {t_roll:.1f}s upd {t_upd:.1f}s)",
                flush=True,
            )
            ck = dict(
                critic=critic.state_dict(),
                optimizer=opt.state_dict(),
                args=vars(args),
                reward=rc.to_dict(),
                iteration=it,
                env_steps=env_steps,
                action_repeat=K,
                curriculum=vec.curriculum_state() if args.start_curriculum else None,
            )
            if it % args.ckpt_every == 0:
                save_checkpoint(out / f"ckpt_{it:04d}.pt", actor, fc, **ck)
            if it % args.latest_every == 0:
                save_checkpoint(out / "latest.pt", actor, fc, **ck)
            write_status(out, "running", it, env_steps)
            if (out / "STOP").exists():
                save_checkpoint(out / "latest.pt", actor, fc, **ck)
                write_status(out, "stopped", it, env_steps)
                print(f"[{args.name}] STOP file: saved latest.pt at it {it}", flush=True)
                return
        if ck is not None:
            save_checkpoint(out / "final.pt", actor, fc, **ck)
        write_status(out, "done", it, env_steps)
        print(f"[{args.name}] done in {time.time() - t_start:.0f}s", flush=True)
    finally:
        log_f.close()
        vec.close()


def summarize(fin: list[dict]) -> dict:
    """Per-iteration means over the episodes that ended in it (training partner distribution)."""
    n = len(fin)

    def mean(key, pred=None):
        xs = [float(e[key]) for e in fin if pred is None or pred(e)]
        return round(float(np.mean(xs)), 4) if xs else float("nan")

    out = {"episodes": n}
    for o in ("success", "detach", "collision", "drop", "timeout"):
        out[o] = round(float(np.mean([e["outcome"] == o for e in fin])), 4) if n else float("nan")
    out.update(
        ep_time=mean("time"),
        ep_return=mean("return"),
        tug=mean("tug"),
        strain=mean("strain"),
        yields=mean("yields"),
        against=mean("against"),
        flips=mean("flips"),
        role_tug=mean("role_tug"),
        role_idle=mean("role_idle"),
        touches=mean("touch_count"),
        contact_time=mean("contact_time"),
    )
    for t in ("T1", "T4", "T8", "Maze"):
        out["success_" + t] = mean("success", lambda e, t=t: e["task"] == t)
    # reverse start curriculum: episodes from the scene's own start, mean skip, worker levels
    out["success_full"] = mean("success", lambda e: e.get("start_skip", 0.0) <= 0)
    out["n_full"] = sum(1 for e in fin if e.get("start_skip", 0.0) <= 0)
    full = [e for e in fin if e.get("start_skip", 0.0) <= 0]
    for o in ("detach", "collision", "timeout"):
        out[o + "_full"] = (
            round(float(np.mean([e["outcome"] == o for e in full])), 4) if full else float("nan")
        )
    out["start_skip"] = mean("start_skip", lambda e: "start_skip" in e)
    out["cur_level"] = mean("cur_level", lambda e: "cur_level" in e)
    return out


if __name__ == "__main__":
    main()
