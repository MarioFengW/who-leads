"""Partners whose correct response is opposite (phase 8).
- LeaderPartner: insists on its own route side (a normal ArmExpert with a fixed side). You must FOLLOW it.
- FollowerPartner: grasps and lifts, then has no plan of its own: it moves its hand in x/y along the
  horizontal force it feels at its wrist (admittance) and keeps the carry height. You must LEAD it.
A policy that always follows deadlocks with a follower; one that always leads one way clashes with
a leader on the other side half the time."""
import numpy as np
from expert import ArmExpert

class FollowerPartner(ArmExpert):
    def __init__(self, env, i, gain=0.12, dead=0.5, fsign=1.0, **kw):   # tuned Dec 14: 0.03/2.0 stalled against the pillar
        super().__init__(env, i, **kw)
        self.gain, self.dead, self.fsign2 = gain, dead, fsign
        self.F0 = None; self.z_hold = None

    def _fworld(self):
        return self._eef_mat() @ self.env.eef_force(self.i)

    def act(self):
        if self.plan is None or self.k < 4:
            a = super().act()
            if self.k >= 4 and self.F0 is None:          # just finished lifting: remember the resting force
                self.F0 = self._fworld(); self.z_hold = self.env.eef_pos(self.i)[2]
            return a
        e = self.env; self.t += 1
        dF = self._fworld() - self.F0
        fxy = np.array([dF[0], dF[1], 0.0])
        n = np.linalg.norm(fxy)
        v = np.zeros(3)
        if n > self.dead: v = self.fsign2 * self.gain * fxy * (n - self.dead) / n
        v[2] = (self.z_hold - e.eef_pos(self.i)[2]) / 0.05 * 4.0 * 0.25
        nv = np.linalg.norm(v); cap = 0.25 * self.speed
        if nv > cap: v *= cap / nv
        R_err = self.R_goal @ self._eef_mat().T
        import robosuite.utils.transform_utils as T
        w = np.clip(T.quat2axisangle(T.mat2quat(R_err)) / 0.5 * 2.0, -1, 1)
        a = np.zeros(7); a[:3] = e.base_rot(self.i).T @ v; a[3:6] = e.base_rot(self.i).T @ w; a[6] = 1.0
        self.last_clean = a.copy(); return a
