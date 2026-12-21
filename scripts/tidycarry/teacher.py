"""Teacher with partner state, student without (team proposal C2): --teacher-input (stage 1) and
--teacher MODEL (stage 2) of train_ppo.py.

Partner state (TEACH_DIM = 8 numbers per learner row, appended after the actor's usual input):
the other seat's base position relative to the own base (x, y in the own base frame, m), its
heading relative to the own (cos, sin), its base velocity in the own base frame (vx, vy, m/s), its
yaw rate (rad/s), and its obstacle sight range (m / 4, capped at 8 m; none = 8 m). Physical state
only: no firmness, style or compliance. A seat that plays through the mirror (self-mirror) gets
the mirrored numbers (y, sin, vy and yaw rate change sign, mirror.py); a pool partner through the
mirror changes nothing for the learner, who plays the real world.

Stage 1, --teacher-input (default off): the actor (and critic) read the usual input plus the
partner state; everything else is the run's recipe. A warm start gives the new inputs zero
weights and mean 0 / var 1. The teacher is never judged or deployed: its files are wider than a
plain model's and must not be used as pool partners or in evaluations (cmd.txt teacher_input:
true). Its gate (proposal): scripted easy success at least 60% on the training partners;
teacher_gate.py reads it from outcomes.jsonl.

Stage 2, --teacher RUN/model.zip (with --teacher-coef C > 0): the student is the normal robot.
Its rows carry the partner state and the trip time (s) after its actor input, and only the
teacher reads them (the student's actor and critic read the first policy_obs_dim numbers; the
student's saved files are the plain policy, critic_lane.Export). After every PPO update (and the
guess phase, if any) an imitation phase runs over the rollout (ADVISOR, Weihs et al. 2021):
    teacher: its own normalizer and policy on the row's actor input + partner state
             (the student's normalizer is undone first; normalized inputs beyond +-clip_obs
             come back clipped);
    advisor: a linear head on the student's actor latent (detached) predicting the teacher's
             action mean, trained by mean squared error in the same phase;
    w(s)   = C * exp(-alpha * sum_i (mu_T,i - mu_A,i)^2 / (2 sigma_T,i^2)) (the KL from the
             teacher to the advisor with the teacher's spread; high only where the student's own
             features already predict the teacher), and 0 while the trip time is below
             --teacher-warmup seconds (the partner is still unknown);
    loss   = mean over rows of w(s) * KL(teacher || student) + advisor MSE,
--teacher-epochs passes (default 1) in --batch-size minibatches with the policy's optimizer.
Logged per update: teacher/kl (mean KL teacher || student), teacher/w (mean weight),
teacher/advisor_mse, teacher/rows (rows after the warm-up). The teacher must have the student's
Reader layout and partner-state width. Not with --critic-lane or --teacher-input.
"""

from __future__ import annotations

import math

import numpy as np
from reader import policy_obs_dim

TEACH_DIM = 8
WARMUP_MAX = 8.0  # s: below the normalizer's clip (10) of a warm-started time column (var 1)
RANGE_CAP, RANGE_SCALE = 8.0, 4.0


def stage(a) -> str | None:
    """"teacher", "student" or None."""
    if getattr(a, "teacher_input", False):
        return "teacher"
    return "student" if getattr(a, "teacher", "") else None


def extra_dim(a) -> int:
    """Columns after the actor's usual input: partner state (teacher, student) and the trip time
    (student)."""
    s = stage(a)
    return 0 if s is None else TEACH_DIM + (s == "student")


def _range(r) -> float:
    r = math.inf if r is None else float(r)
    return min(r, RANGE_CAP) / RANGE_SCALE


def partner_state(raw: dict, ranges, seats, flips=()) -> np.ndarray:
    """(len(seats), TEACH_DIM) float32: each seat's view of the other seat (module doc). raw:
    env.raw_state(); ranges: (range seat 0, seat 1); flips: seats that play through the mirror."""
    pose = np.asarray(raw["robot_pose"], float)
    vel = np.asarray(raw["robot_vel"], float)
    out = np.zeros((len(seats), TEACH_DIM), np.float32)
    for i, s in enumerate(seats):
        o = 1 - s
        c, sn = math.cos(pose[s, 2]), math.sin(pose[s, 2])
        dx, dy = pose[o, :2] - pose[s, :2]
        rel = pose[o, 2] - pose[s, 2]
        vx, vy = vel[o, :2]
        row = [c * dx + sn * dy, -sn * dx + c * dy, math.cos(rel), math.sin(rel),
               c * vx + sn * vy, -sn * vx + c * vy, vel[o, 2], _range(ranges[o])]
        if s in flips:  # the mirrored world, in the own frame: y -> -y
            for k in (1, 3, 5, 6):
                row[k] = -row[k]
        out[i] = row
    return out


def seat_ranges(params) -> tuple:
    r = params.obstacle_range
    return tuple(r) if isinstance(r, (tuple, list)) else (r, r)


def lane_columns(ln) -> np.ndarray:
    """The extra columns of a lanes.Lane's learner rows (in Lane._mine's row order)."""
    seats = (ln.seat,) if ln.partners else (0, 1)
    flips = () if ln.partners or ln.flip is None else (ln.flip,)
    cols = partner_state(ln.env.raw_state(), seat_ranges(ln.env.params), seats, flips)
    if stage(ln.a) == "student":
        cols = np.concatenate((cols, np.full((len(seats), 1), ln.env.time, np.float32)), 1)
    return cols


def check(a) -> None:
    """Refuse bad stage settings before any worker starts."""
    s = stage(a)
    if getattr(a, "teacher_input", False) and getattr(a, "teacher", ""):
        raise SystemExit("--teacher-input (stage 1) and --teacher (stage 2) are separate runs")
    if s and getattr(a, "critic_lane", False):
        raise SystemExit("--teacher-input / --teacher are not combined with --critic-lane")
    if s and getattr(a, "reader_norm_init", 0):
        raise SystemExit("--teacher-input / --teacher are not combined with --reader-norm-init")
    for name in ("teacher_coef", "teacher_alpha", "teacher_warmup"):
        v = getattr(a, name, 0.0)
        if not (math.isfinite(v) and v >= 0.0):
            raise SystemExit(f"--{name.replace('_', '-')} must be finite and >= 0, got {v}")
    if getattr(a, "teacher_warmup", 0.0) >= WARMUP_MAX:
        raise SystemExit(f"--teacher-warmup must be below {WARMUP_MAX} s: the trip time is read "
                         "back through the normalizer, which clips at 10 (warm-started: var 1)")
    if getattr(a, "teacher_epochs", 1) < 1:
        raise SystemExit("--teacher-epochs must be >= 1")
    if s == "student" and not getattr(a, "teacher_coef", 0.0):
        raise SystemExit("--teacher needs --teacher-coef C > 0")
    from lanes import pool_spec, run_cfg

    for name, path in pool_spec(a):  # a teacher's input is wider than any partner seat gives
        if (run_cfg(path) or {}).get("teacher_input"):
            raise SystemExit(f"--pool {name}: {path} is a --teacher-input run (never a partner)")


def load_teacher(a):
    """(PPO model, VecNormalize) of --teacher, checked against this run's layout."""
    from cross_eval import load

    model, norm, cfg = load(a.teacher)
    if not cfg.get("teacher_input"):
        raise SystemExit(f"--teacher {a.teacher}: not a --teacher-input run (its cmd.txt)")
    mine = (int(a.reader or 0), int(a.reader_long or 0))
    theirs = (int(cfg.get("reader") or 0), int(cfg.get("reader_long") or 0))
    if mine != theirs:
        raise SystemExit(f"--teacher {a.teacher}: Reader layout {theirs}, this run {mine}")
    width = policy_obs_dim(*mine) + TEACH_DIM
    if model.observation_space.shape != (width,) or norm.obs_rms.mean.shape != (width,):
        raise SystemExit(f"--teacher {a.teacher}: input width "
                         f"{model.observation_space.shape}, expected {width}")
    model.policy.set_training_mode(False)
    return model, norm


def with_advisor(cls, a, teacher, venv, actor_dim: int):
    """`cls` (PPO, GuessPPO or a std_bounded one) with the imitation phase after train(); under
    --std-max the noise is clamped again after the phase."""
    import torch as th
    from noise import clamp_std, std_args

    t_model, t_norm = teacher

    class Advised(cls):
        def train(self) -> None:
            super().train()
            self.train_teacher()
            clamp_std(self.policy, std_args(a)[1])

        def train_teacher(self) -> dict:
            buf = self.rollout_buffer
            obs = buf.observations.reshape(-1, buf.observations.shape[-1])
            raw = venv.unnormalize_obs(obs)
            keep = raw[:, -1] >= a.teacher_warmup  # trip time (s)
            if not keep.any():
                self.logger.record("teacher/rows", 0)
                return {}
            t_in = t_norm.normalize_obs(raw[keep, :actor_dim + TEACH_DIM]).astype(np.float32)
            with th.no_grad():
                td = t_model.policy.get_distribution(th.as_tensor(t_in)).distribution
                t_mean, t_std = td.mean.to(self.device), td.stddev.to(self.device)
            obs_t = th.as_tensor(obs[keep], device=self.device)
            pol = self.policy
            pol.set_training_mode(True)
            for _ in range(a.teacher_epochs):
                for idx in th.randperm(len(obs_t), device=self.device).split(self.batch_size):
                    out = self._teacher_loss(obs_t[idx], t_mean[idx], t_std[idx])
                    pol.optimizer.zero_grad()
                    out["loss"].backward()
                    th.nn.utils.clip_grad_norm_(pol.parameters(), self.max_grad_norm)
                    pol.optimizer.step()
            with th.no_grad():
                out = self._teacher_loss(obs_t, t_mean, t_std)
            log = {"teacher/kl": float(out["kl"].mean()), "teacher/w": float(out["w"].mean()),
                   "teacher/advisor_mse": float(out["mse"]), "teacher/rows": int(len(obs_t))}
            for k, v in log.items():
                self.logger.record(k, v)
            return log

        def _teacher_loss(self, obs, t_mean, t_std) -> dict:
            pol = self.policy
            feats = pol.extract_features(obs, pol.pi_features_extractor)
            latent = pol.mlp_extractor.forward_actor(feats)
            dist = pol._get_action_dist_from_latent(latent).distribution
            kl = th.distributions.kl_divergence(th.distributions.Normal(t_mean, t_std),
                                                dist).sum(1)
            adv = pol.advisor_net(latent.detach())
            mse = ((adv - t_mean) ** 2).sum(1).mean()
            gap = (((adv.detach() - t_mean) ** 2) / (2 * t_std ** 2)).sum(1)
            w = a.teacher_coef * th.exp(-a.teacher_alpha * gap)
            return {"loss": (w * kl).mean() + mse, "kl": kl.detach(), "w": w, "mse": mse.detach()}

    return Advised


def gate(rows: list[dict], style: str = "easy", last: int = 3) -> dict:
    """Scripted `style` success over the last `last` outcomes rows that have such trips."""
    hits = []
    for r in rows:
        n = s = 0
        for kind, (trips, ok) in r.get("by_kind", {}).items():
            if kind.endswith(f"@s:{style}") or f"@s:{style}~" in kind:
                n, s = n + trips, s + ok
        if n:
            hits.append((r["robot_steps"], n, s))
    tail = hits[-last:]
    trips, ok = sum(x[1] for x in tail), sum(x[2] for x in tail)
    return {"style": style, "rows": [x[0] for x in tail], "trips": trips, "successes": ok,
            "rate": ok / trips if trips else None}
