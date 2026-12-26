"""CoopCarry with one 'head' camera per arm (phase 8: camera robot).

Each arm gets its own camera, fixed beside and above its own base (on the start side of the table,
like a shoulder camera), looking across the table. It sees the pot, the pillar and the partner arm.
(A camera straight behind the base was tried first: the arm's own body blocks the view.) An arm only ever gets its own camera.
The robosuite wrist cameras (robotN_eye_in_hand) are available too, for comparison.

obs_cam(i) returns the student's non-image input: own joints, own hand pose, own gripper,
and (optionally) own wrist force/torque. No pot pose, no partner state.
"""
import numpy as np
from coop_env import CoopCarry

HEAD_POS = {0: np.array([-0.55, -0.65, 1.45]), 1: np.array([-0.55, 0.65, 1.45])}
HEAD_TARGET = np.array([0.02, 0.0, 0.85])
HEAD_FOVY = 60


def lookat_quat(pos, target, up=(0, 0, 1)):
    """MuJoCo camera looks along its -z axis with +y up. Return wxyz quat."""
    f = target - pos; f = f / np.linalg.norm(f)
    z = -f
    x = np.cross(np.asarray(up, float), z); x /= np.linalg.norm(x)
    y = np.cross(z, x)
    R = np.stack([x, y, z], 1)
    w = np.sqrt(max(1e-12, 1 + R[0, 0] + R[1, 1] + R[2, 2])) / 2
    return np.array([w, (R[2, 1] - R[1, 2]) / (4 * w), (R[0, 2] - R[2, 0]) / (4 * w), (R[1, 0] - R[0, 1]) / (4 * w)])


class CamCarry(CoopCarry):
    def __init__(self, cams=("head0", "head1"), size=84, dpos=(0, 0, 0), yaw_deg=0.0, pitch_deg=0.0,
                 img_noise=0.0, bright=1.0, **kw):
        """Robustness knobs (test-time only): dpos shifts the head cameras (m), yaw/pitch turn them (deg),
        img_noise adds Gaussian pixel noise (std, 0-255 scale), bright scales image brightness."""
        self.dpos, self.yaw_deg, self.pitch_deg = np.asarray(dpos, float), yaw_deg, pitch_deg
        self.img_noise, self.bright = img_noise, bright
        self.noise_rng = np.random.default_rng(99)
        # images are rendered on demand with render_cam() (only when the policy decides, every 5 steps),
        # so robosuite's per-step camera observables are off
        kw.update(has_offscreen_renderer=True, use_camera_obs=False)
        # soft resets: robosuite's default hard reset rebuilds the sim and GL renderer every episode,
        # which corrupts memory under WSL EGL after 20-30 resets. Pot placement is still randomized.
        kw.setdefault("hard_reset", False)
        self.cams, self.size = cams, size
        super().__init__(**kw)

    def _load_model(self):
        super()._load_model()
        import xml.etree.ElementTree as ET
        from robosuite.utils.mjcf_utils import array_to_string
        for i in (0, 1):   # add to the merged task model (the arena was already copied into it)
            pos = HEAD_POS[i] + self.dpos
            f = HEAD_TARGET - HEAD_POS[i]                     # aim direction, then optional yaw / pitch
            y, p = np.radians(self.yaw_deg), np.radians(self.pitch_deg)
            f = np.array([[np.cos(y), -np.sin(y), 0], [np.sin(y), np.cos(y), 0], [0, 0, 1]]) @ f
            h = np.hypot(f[0], f[1]); el = np.arctan2(f[2], h) + p
            f = np.array([f[0] / h * np.cos(el), f[1] / h * np.cos(el), np.sin(el)])
            q = lookat_quat(pos, pos + f)
            self.model.worldbody.append(ET.Element("camera", attrib=dict(
                name=f"head{i}", mode="fixed", pos=array_to_string(pos),
                quat=array_to_string(q), fovy=str(HEAD_FOVY))))

    hide_test = ()   # test-time: extra body-name prefixes to hide in every image (e.g. ("pot",) or ("robot1_", "gripper1_"))

    def render_cam(self, name, size=None, hide_arm=None):
        """uint8 HxWx3, upright (MuJoCo renders upside down).
        hide_arm=j makes arm j (links + gripper) invisible in this image only (pot-only camera control)."""
        s = size or self.size
        pre = tuple(self.hide_test) + ((f"robot{hide_arm}_", f"gripper{hide_arm}_") if hide_arm is not None else ())
        if not pre:
            return self._perturb(self.sim.render(width=s, height=s, camera_name=name)[::-1].copy())
        m = self.sim.model
        ids = [g for g in range(m.ngeom) if m.body(m.geom_bodyid[g]).name.startswith(pre)]
        rgba, mat = m.geom_rgba[ids].copy(), m.geom_matid[ids].copy()
        m.geom_rgba[ids, 3] = 0.0; m.geom_matid[ids] = -1
        try: return self._perturb(self.sim.render(width=s, height=s, camera_name=name)[::-1].copy())
        finally: m.geom_rgba[ids] = rgba; m.geom_matid[ids] = mat

    def set_head_pose(self, i, dpos=(0, 0, 0), yaw_deg=0.0, pitch_deg=0.0):
        """Move/turn head camera i at run time (training-time randomization), relative to its default pose."""
        m = self.sim.model; cid = m.camera_name2id(f"head{i}")
        pos = HEAD_POS[i] + np.asarray(dpos, float)
        f = HEAD_TARGET - HEAD_POS[i]
        y, p = np.radians(yaw_deg), np.radians(pitch_deg)
        f = np.array([[np.cos(y), -np.sin(y), 0], [np.sin(y), np.cos(y), 0], [0, 0, 1]]) @ f
        h = np.hypot(f[0], f[1]); el = np.arctan2(f[2], h) + p
        f = np.array([f[0] / h * np.cos(el), f[1] / h * np.cos(el), np.sin(el)])
        m.cam_pos[cid] = pos; m.cam_quat[cid] = lookat_quat(pos, pos + f)

    def randomize_view(self, rng, i=0):
        """Training-time domain randomization: camera within +-5 cm, +-10 deg yaw, +-5 deg pitch; brightness 0.6-1.4."""
        self.set_head_pose(i, rng.uniform(-0.05, 0.05, 3), rng.uniform(-10, 10), rng.uniform(-5, 5))
        self.bright = float(rng.uniform(0.6, 1.4))

    def _perturb(self, im):
        if self.img_noise == 0 and self.bright == 1.0: return im
        x = im.astype(np.float32) * self.bright
        if self.img_noise: x += self.noise_rng.normal(0, self.img_noise, x.shape)
        return np.clip(x, 0, 255).astype(np.uint8)

    def obs_cam(self, i, force=True):
        r = self.robots[i]; pf = r.robot_model.naming_prefix; ob = self._observables
        parts = [ob[f"{pf}joint_pos_cos"].obs, ob[f"{pf}joint_pos_sin"].obs, ob[f"{pf}joint_vel"].obs,
                 self.eef_pos(i), ob[f"{pf}eef_quat"].obs, ob[f"{pf}gripper_qpos"].obs]
        if force: parts += [self.eef_force(i) / 50.0, self.eef_torque(i) / 5.0]
        return np.concatenate([np.asarray(p, dtype=np.float32).ravel() for p in parts])
