"""Scripted expert for one arm. Each arm runs its own copy; style knobs change
speed, start delay, route side and action noise, so we can create varied partners."""
import numpy as np
import robosuite.utils.transform_utils as T
from coop_env import OBST_POS, GOAL_XY

class ArmExpert:
    def __init__(self, env, i, side=+1, speed=1.0, delay=0, noise=0.0, lift=0.09, detour=0.14, rng=None,
                 pause_stage=None, pause_len=0, follow=False, feel=False, fsign=-1.0):
        self.env, self.i, self.side = env, i, side
        self.speed, self.delay, self.noise = speed, delay, noise
        self.lift, self.detour = lift, detour
        self.rng = rng or np.random.default_rng()
        self.t = 0; self.k = 0; self.wait = 0; self.plan = None
        self.partner = None   # set to the other ArmExpert to let this expert wait for it (privileged sync)
        self.pause_stage, self.pause_len, self.paused = pause_stage, pause_len, 0
        self.follow = follow  # adaptive teacher: while carrying, track the partner's hand rigidly (privileged)
        self.idle = False; self.offset = None
        self.feel, self.fsign = feel, fsign   # feel: adapt only from what this arm senses (pot pose, own wrist force)

    def _eef_mat(self):
        e = self.env
        return np.array(e.sim.data.site_xmat[e.robots[self.i].eef_site_id["right"]]).reshape(3, 3)

    def _make_plan(self):
        e, i = self.env, self.i
        c, s_ = np.cos(np.pi / 2), np.sin(np.pi / 2)
        Rz = np.array([[c, -s_, 0], [s_, c, 0], [0, 0, 1]])
        self.R_goal = Rz @ self._eef_mat()     # yaw 90 deg so fingers close across the handle bar
        h = e.handle_pos(i)
        off = h - e.pot_pos()               # handle offset from pot centre (xy kept)
        z0 = h[2]
        zl = z0 + self.lift
        def at(px, py, z): return np.array([px + off[0], py + off[1], z])
        p = e.pot_pos()
        dy = self.side * self.detour
        # (target, gripper, hold_steps)
        self.plan = [
            (h + [0, 0, 0.08], -1, 0),
            (h + [0, 0, -0.005], -1, 0),
            (h + [0, 0, -0.005], 1, 15),
            (at(p[0], p[1], zl), 1, 0),
            (at(p[0] + 0.03, dy, zl), 1, 0),
            (at(OBST_POS[0] + 0.13, dy, zl), 1, 0),
            (at(GOAL_XY[0], GOAL_XY[1], zl), 1, 0),
            (at(GOAL_XY[0], GOAL_XY[1], zl), 1, 10**9),
        ]

    def act(self):
        e = self.env
        if self.plan is None: self._make_plan()
        self.t += 1
        hold_still = np.array([0, 0, 0, 0, 0, 0, 1.0 if self.k >= 2 else -1.0])
        if self.t <= self.delay:
            self.idle = True; self.last_clean = hold_still; return hold_still.copy()
        if self.pause_stage is not None and self.k == self.pause_stage and self.paused < self.pause_len:
            self.paused += 1; self.idle = True; self.last_clean = hold_still; return hold_still.copy()
        self.idle = False
        tgt, grip, hold = self.plan[self.k]
        if self.follow and self.partner is not None:
            self.speed = self.partner.speed                    # adapt pace to the partner (privileged)
            if self.k >= 2 and self.partner.idle:              # partner stopped while we hold the pot: wait
                self.last_clean = hold_still; return hold_still.copy()
        err = tgt - e.eef_pos(self.i)
        timed = 0 < hold < 10**6           # gripper stages advance on time, not position
        tol = 0.015 if self.k < 3 else 0.035      # looser while both arms hold the pot
        self.stage_t = getattr(self, 'stage_t', 0) + 1
        if timed or np.linalg.norm(err) < tol or self.stage_t > 150 / max(self.speed, 0.2):
            self.wait += 1
            if self.feel:
                dz = e.handle_pos(self.i)[2] - e.handle_pos(1 - self.i)[2]
                partner_ready = self.k != 3 or (e.lifted() and abs(dz) < 0.025)   # both sides up
            else:
                partner_ready = self.partner is None or self.k < 2 or self.partner.k >= self.k
            if self.wait > hold and self.k < len(self.plan) - 1 and partner_ready:
                self.k += 1; self.wait = 0; self.stage_t = 0
        v = err / 0.05 * 4.0                   # P-gain, normalised action units
        # slow styles: move at 0.8x on a fraction of steps and hold still otherwise
        # (tiny OSC deltas cannot carry the pot, so slowness is done by duty cycle)
        eff = self.speed
        if self.speed < 0.8 and self.k >= 3:
            self.duty = getattr(self, "duty", 0.0) + self.speed / 0.8
            if self.duty < 1.0:
                self.last_clean = hold_still; return hold_still.copy()
            self.duty -= 1.0; eff = 0.8
        n = np.linalg.norm(v); cap = 0.25 * eff
        if n > cap: v = v * cap / n
        if self.feel and self.k >= 3:
            dz = e.handle_pos(self.i)[2] - e.handle_pos(1 - self.i)[2]   # >0: my side is higher
            if dz > 0.03:                 # lifting alone: partner not holding / not lifting yet
                v = np.array([0.0, 0.0, -0.15])          # lower my side and wait
            elif dz > 0.015:
                v = v * 0.0                               # hold still until the other side comes up
            elif dz < -0.03:
                v = v + np.array([0, 0, 0.15])            # partner is higher: catch up
            F = e.eef_force(self.i); Fxy = np.array([F[0], F[1], 0.0])
            if np.linalg.norm(Fxy) > 4.0:                 # being pushed or pulled sideways: give way
                v = v + self.fsign * 0.04 * Fxy
                if np.dot(v[:2], self.fsign * Fxy[:2]) < 0: v[:2] *= 0.3   # don't fight the pull
        v_base = e.base_rot(self.i).T @ v      # controller expects base-frame deltas
        R_err = self.R_goal @ self._eef_mat().T
        rotvec = T.quat2axisangle(T.mat2quat(R_err))
        w = np.clip(rotvec / 0.5 * 2.0, -1, 1)
        a = np.zeros(7); a[:3] = v_base; a[3:6] = e.base_rot(self.i).T @ w; a[6] = grip
        self.last_clean = a.copy()           # label for imitation (executed action may be noisy)
        if self.noise: a[:3] += self.rng.normal(0, self.noise, 3)
        return a
