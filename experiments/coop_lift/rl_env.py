"""RL environment for residual fine-tuning of a learned arm.
Arm 0 is controlled by a frozen BC policy (BC-13) plus a small learned correction (the residual).
Arm 1 is a scripted partner with a random style from the TRAINING pool; it waits for our grasp.
One RL step = one action chunk (5 sim steps). The residual shifts the hand-motion part of the
5 actions; the gripper stays with the BC policy.
Observation for RL = the same input BC-13 sees (force + 0.4 s memory) + the BC action chunk.
Reward: +10 on success, -5 if the pot is dropped, -0.02 per degree of tilt above 5 per chunk,
small +0.5 per cm of progress toward the goal (so waiting is not free but tipping costs more)."""
import os, sys, numpy as np, torch, gymnasium as gym
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from coop_env import CoopCarry, GOAL_XY
from expert import ArmExpert
from evaluate2 import load, GraspProxy
from bc import Policy, select
from bc_pool import LAGS
from gen_pool_demos import sample_style
EXEC = 5; RES_SCALE = float(os.environ.get("RES_SCALE", 0.5))   # max residual on hand x/y/z

def sample_pref_style(rng):
    """Partner with hidden preferences: pool timing + its own carry height and detour width."""
    st = sample_style(rng)
    st.update(lift=float(rng.uniform(0.04, 0.16)), detour=float(rng.uniform(0.08, 0.20)))
    return st

def sample_role_style(rng):
    """Stage B: partner whose correct response is opposite. 'leader' insists on its own route side
    (you must follow); 'follower' only moves where it is pushed after lifting (you must lead)."""
    st = sample_style(rng); st["role"] = str(rng.choice(["leader", "follower"])); return st

NCTX = 8
NORACLE = 2   # context = mean summary of earlier tries with the same partner + a "have tries" flag

class ResidualCarryEnv(gym.Env):
    """family: 'pool' (timing styles, phase 6) or 'pref' (timing + hidden carry height / detour width).
    tries: the same partner is kept for this many consecutive episodes (a 'series of tries').
    context: if True the observation also gets a summary of the earlier tries in the series,
    built only from what arm 0 can sense (pot pose, own wrist force, own result)."""
    def __init__(self, pol_dir, tag, mode="force", partner_style=None, T=700, seed=0,
                 family="pool", tries=1, context=False, oracle=False, nstyles=0):
        self.family, self.tries, self.context, self.oracle = family, tries, context, oracle
        self.style_list = None
        if nstyles > 0:   # Stage C: train with only this many distinct partners (fixed list, same for every env)
            r = np.random.default_rng(4242); fn = sample_role_style if family == "role" else sample_style
            self.style_list = []
            for k in range(nstyles):
                st = fn(r); st["side"] = int(r.choice([-1, 1]))
                if family == "role" and k < 2: st["role"] = ["leader", "follower"][k]   # always both roles
                self.style_list.append(st)
        self.series_left = 0; self.summaries = []
        sys.modules["__main__"].Policy = Policy; torch.set_num_threads(1)
        self.base = load(pol_dir, tag, 0); self.mode = mode; self.T = T
        self.env = CoopCarry(); self.rng = np.random.default_rng(seed); self.fixed_style = partner_style
        self.env.reset(); od = 5 * len(select(self.env.obs_for(0, 'force+partner'), mode)) + EXEC * 7 + (NCTX if context else 0) + (NORACLE if oracle else 0)
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (od,), np.float32)
        self.action_space = gym.spaces.Box(-1, 1, (3,), np.float32)

    def _hist(self):
        n = len(self.past); return np.concatenate([self.past[max(n - 1 - l, 0)] for l in LAGS])

    def _obs(self):
        h = self._hist()
        with torch.no_grad(): ch = self.base(torch.tensor(h, dtype=torch.float32)[None])[0].numpy()[:EXEC]
        self.chunk = ch
        x = np.concatenate([(h - self.base.mu.numpy()) / self.base.sd.numpy(), ch.ravel()])
        if self.context: x = np.concatenate([x, self.ctx])
        if self.oracle: x = np.concatenate([x, self._oracle()])
        return x.astype(np.float32)

    def _oracle(self):
        """Upper bound: the arm is told the partner's type (leader + its side, or follower)."""
        lead = self.style.get("role", "leader") == "leader"
        return np.array([float(lead), float(self.side) if lead else 0.0])

    def _ctx(self):
        if not self.summaries: return np.zeros(NCTX)
        return np.concatenate([np.mean(self.summaries, 0), [1.0]])

    def _summary(self):
        """What arm 0 felt during the last try (7 numbers, roughly unit scale)."""
        tr = self.trace; e = self.env
        if tr:
            a = np.array(tr)   # rows: pot height above rest, pot y, |Fxy|, Fz  (only while lifted)
            hz, ymax = a[:, 0].mean(), a[np.argmax(np.abs(a[:, 1])), 1]
            fxy, fz = a[:, 2].mean(), a[:, 3].mean()
        else: hz = ymax = fxy = fz = 0.0
        return np.array([hz / 0.1, ymax / 0.15, fxy / 10, fz / 10, e.stats["max_tilt_deg"] / 45,
                         float(e.task_success()), self.t / self.T])

    def _observe(self):
        self.past.append(select(self.env.obs_for(0, "force+partner"), self.mode))

    def reset(self, seed=None, options=None):
        e = self.env
        if getattr(self, "trace", None) is not None and self.series_left > 0:
            self.summaries.append(self._summary())          # finish the previous try of this series
        if self.series_left <= 0:                          # new partner: new series
            self.series_left = self.tries; self.summaries = []
            self.side = int(self.rng.choice([-1, 1]))
            if self.fixed_style is not None: self.style = dict(self.fixed_style)
            elif self.style_list is not None: self.style = dict(self.style_list[self.rng.integers(len(self.style_list))])
            elif self.family == "pref": self.style = sample_pref_style(self.rng)
            elif self.family == "role": self.style = sample_role_style(self.rng)
            else: self.style = sample_style(self.rng)
            if "side" in self.style: self.side = int(self.style["side"])
        self.series_left -= 1; self.try_idx = self.tries - 1 - self.series_left
        self.ctx = self._ctx(); self.trace = []
        e.reset(); self.t = 0; self.past = []
        st = {k: v for k, v in self.style.items() if k not in ("role", "kind")}; st.setdefault("side", self.side)
        if self.style.get("role") == "follower":
            from partners_v2 import FollowerPartner
            self.partner = FollowerPartner(e, 1, rng=self.rng, **st)
        else: self.partner = ArmExpert(e, 1, rng=self.rng, **st)
        self.partner.partner = GraspProxy(e, 0)
        self._observe(); self.prev_d = np.linalg.norm(e.pot_pos()[:2] - GOAL_XY)
        return self._obs(), {}

    def step(self, action):
        e = self.env; r = 0.0; done = False; info = {}
        for k in range(EXEC):
            a = self.chunk[k].copy(); a[:3] += RES_SCALE * np.asarray(action)
            a[6] = 1.0 if a[6] > 0 else -1.0
            e.step(np.concatenate([a, self.partner.act()])); self.t += 1
            if k < EXEC - 1: self._observe()
            if e.lifted():
                F = e.eef_force(0); p = e.pot_pos()
                self.trace.append([p[2] - e.rest_z, p[1], float(np.hypot(F[0], F[1])), float(F[2])])
        self._observe()
        d = np.linalg.norm(e.pot_pos()[:2] - GOAL_XY); r += 50.0 * (self.prev_d - d); self.prev_d = d
        r -= 0.02 * max(0.0, e.tilt_deg() - 5.0)
        if e.task_success(): r += 10.0; done = True; info["is_success"] = True
        elif e.stats["max_tilt_deg"] > 60 or (e.lifted() is False and self.t > 150 and not (e.grasping(0) or e.grasping(1)) and e.stats["max_tilt_deg"] > 20):
            r -= 5.0; done = True; info["is_success"] = False
        trunc = self.t >= self.T
        if trunc and not done: info["is_success"] = False
        return self._obs(), float(r), done, trunc, info
