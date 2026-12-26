"""Phase 8: camera student distilled from the state-based RL teacher.

Teacher: RL-1 = BC-13 + residual PPO (rl_models/rl1_pc.zip). It is told the pot's exact pose
(position, tilt, own handle position) plus own joints, own wrist force and 0.4 s of memory.

Student: never told the pot pose. Inputs, chosen per variant:
  - 'sight'  : own camera (2 frames, now and 0.5 s ago, 84x84) + own joints/hand/gripper
  - 'touch'  : own joints/hand/gripper + own wrist force/torque (no camera at all)
  - 'both'   : camera + own joints/hand/gripper + own wrist force/torque
  - 'potcam' : like 'sight' but the partner's arm is invisible in the image (control: pot only)
With AUG=1 during collect, every run gets a random camera pose (+-5 cm, +-10 deg yaw, +-5 deg pitch)
and brightness (0.6-1.4): the student is trained on varied views (robustness experiment).
All variants get the same 0.4 s memory of their non-image inputs as the teacher.

Training: DAgger. Round 0 the teacher drives; later rounds the student drives and the teacher
labels every decision ('what would you do here?'). Partners: the training pool, as for RL-1.

Usage (on the PC, MUJOCO_GL=egl):
  python cam_student.py collect OUTDIR ROUND NEPS [VARIANT]    # ROUND 0: teacher drives (VARIANT sets how images are drawn)
  python cam_student.py train   OUTDIR VARIANT                 # trains on all rounds in OUTDIR
  python cam_student.py eval    OUTDIR VARIANT N               # 8-partner benchmark, n per partner
"""
import os, sys, glob, json, time, numpy as np, torch, torch.nn as nn
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cam_env import CamCarry
from expert import ArmExpert
from evaluate2 import PARTNERS, GraspProxy, Runner, load
from bc import Policy, select
from bc_pool import LAGS
from rl_env import RES_SCALE, EXEC
from gen_pool_demos import sample_style

TEACHER_ZIP = os.environ.get("TEACHER", "rl_models/rl1_pc.zip")
BASE_DIR, BASE_TAG = "policies_practice", "pr2_force_hist"
CAM, SIZE, IMG_LAG = "head0", 84, 2          # image now and 2 decisions (10 steps = 0.5 s) ago
T_MAX = 1200
VARIANTS = {"sight": dict(img=True, force=False), "touch": dict(img=False, force=True),
            "both": dict(img=True, force=True),
            # control: camera with the partner's arm made invisible (sees the pot, not the partner)
            "potcam": dict(img=True, force=False, hide=True)}
HIDE_ARM = 1   # the partner arm, hidden in 'hide' variants


# ---------------- teacher ----------------
class Teacher:
    """RL-1 on its privileged state. observe() every sim step; chunk() at decisions."""
    def __init__(self, model, base):
        self.m, self.base, self.past = model, base, []
    def observe(self, env):
        self.past.append(select(env.obs_for(0, "force+partner"), "force"))
    def chunk(self):
        n = len(self.past); h = np.concatenate([self.past[max(n - 1 - l, 0)] for l in LAGS])
        with torch.no_grad(): ch = self.base(torch.tensor(h, dtype=torch.float32)[None])[0].numpy()[:EXEC]
        x = np.concatenate([(h - self.base.mu.numpy()) / self.base.sd.numpy(), ch.ravel()]).astype(np.float32)
        r, _ = self.m.predict(x, deterministic=True)
        ch = ch.copy(); ch[:, :3] += RES_SCALE * np.clip(r, -1, 1); return ch


# ---------------- student ----------------
class Student(nn.Module):
    def __init__(self, dprop, img=True, hid=512):
        super().__init__()
        self.img = img
        if img:
            self.cnn = nn.Sequential(nn.Conv2d(6, 32, 8, 4), nn.ReLU(), nn.Conv2d(32, 64, 4, 2), nn.ReLU(),
                                     nn.Conv2d(64, 64, 3, 1), nn.ReLU(), nn.Flatten(), nn.Linear(64 * 7 * 7, 256), nn.ReLU())
        self.mlp = nn.Sequential(nn.Linear(dprop + (256 if img else 0), hid), nn.ReLU(), nn.Linear(hid, hid), nn.ReLU(),
                                 nn.Linear(hid, EXEC * 7))
        self.register_buffer("mu", torch.zeros(dprop)); self.register_buffer("sd", torch.ones(dprop))
    def forward(self, prop, ims=None):
        x = (prop - self.mu) / self.sd
        if self.img: x = torch.cat([x, self.cnn(ims.float() / 255.0 - 0.5)], 1)   # ims: B,6,84,84 uint8
        return self.mlp(x).view(-1, EXEC, 7)


class StudentRunner:
    """Arm 0 driven by the student. Keeps its own memory, decides every EXEC steps."""
    def __init__(self, net, variant, dev="cpu"):
        self.net, self.v, self.dev = net, VARIANTS[variant], dev; self.past = []; self.ims = []; self.buf = []
    def observe(self, env):
        self.past.append(env.obs_cam(0, force=self.v["force"]))
    def features(self, env):
        n = len(self.past); prop = np.concatenate([self.past[max(n - 1 - l, 0)] for l in LAGS]).astype(np.float32)
        if not self.v["img"]: return prop, None
        self.ims.append(env.render_cam(CAM, SIZE, hide_arm=HIDE_ARM if self.v.get("hide") else None)); k = len(self.ims)
        ims = np.concatenate([self.ims[-1], self.ims[max(k - 1 - IMG_LAG, 0)]], 2).transpose(2, 0, 1)
        return prop, ims
    def decide(self, prop, ims):
        with torch.no_grad():
            p = torch.tensor(prop)[None].to(self.dev)
            i = torch.tensor(ims)[None].to(self.dev) if ims is not None else None
            return self.net(p, i)[0].cpu().numpy()


def binarize(a):
    a = a.copy(); a[6] = 1.0 if a[6] > 0 else -1.0; return a


# ---------------- data collection (DAgger) ----------------
def _load_teacher():
    from stable_baselines3 import PPO
    sys.modules["__main__"].Policy = Policy
    return Teacher(PPO.load(TEACHER_ZIP, device="cpu"), load(BASE_DIR, BASE_TAG, 0))

def collect_job(args):
    outdir, rnd, ep0, neps, variant, seed = args
    torch.set_num_threads(1)
    tm = _load_teacher(); env = CamCarry(cams=(CAM,), size=SIZE); rng = np.random.default_rng(seed)
    net = None
    if rnd > 0: net = load_student(outdir, variant, rnd - 1)
    stats = []
    for ep in range(ep0, ep0 + neps):
        fn = os.path.join(outdir, f"r{rnd}_ep{ep:04d}.npz")
        if os.path.exists(fn): continue          # resume after a crash
        env.reset(); teacher = Teacher(tm.m, tm.base)
        if os.environ.get("AUG") == "1": env.randomize_view(rng)     # camera pose + brightness randomized per run
        style = sample_style(rng); side = int(rng.choice([-1, 1]))
        B = ArmExpert(env, 1, side=side, rng=rng, **style); B.partner = GraspProxy(env, 0)
        # every variant's inputs are recorded, so one dataset trains all variants
        pastF, pastN, ims = [], [], []
        I, PF, PN, Y = [], [], [], []; buf = []
        for t in range(T_MAX):
            teacher.observe(env); pastF.append(env.obs_cam(0, force=True)); pastN.append(env.obs_cam(0, force=False))
            if not buf:
                n = len(pastF)
                pf = np.concatenate([pastF[max(n - 1 - l, 0)] for l in LAGS]).astype(np.float32)
                pn = np.concatenate([pastN[max(n - 1 - l, 0)] for l in LAGS]).astype(np.float32)
                ims.append(env.render_cam(CAM, SIZE, hide_arm=HIDE_ARM if VARIANTS[variant].get("hide") else None)); k = len(ims)
                lab = teacher.chunk()
                I.append(ims[-1]); PF.append(pf); PN.append(pn); Y.append(lab)
                if net is None: act = lab
                else:
                    v = VARIANTS[variant]
                    st = np.concatenate([ims[-1], ims[max(k - 1 - IMG_LAG, 0)]], 2).transpose(2, 0, 1) if v["img"] else None
                    act = StudentRunner(net, variant).decide(pf if v["force"] else pn, st)
                buf = list(act)
            env.step(np.concatenate([binarize(buf.pop(0)), B.act()]))
            if env.task_success(): break
        stats.append(env.task_success())
        np.savez_compressed(fn, img=np.array(I, np.uint8),
                            pf=np.array(PF, np.float32), pn=np.array(PN, np.float32), y=np.array(Y, np.float32),
                            success=env.task_success())
    return stats


# ---------------- training ----------------
def load_data(outdir, variant):
    v = VARIANTS[variant]; P, IM, IDX, Y = [], [], [], []; off = 0
    for f in sorted(glob.glob(os.path.join(outdir, "r*_ep*.npz"))):
        d = np.load(f); n = len(d["y"])
        P.append(d["pf"] if v["force"] else d["pn"]); Y.append(d["y"])
        if v["img"]:
            IM.append(d["img"]); k = np.arange(n)
            IDX.append(np.stack([off + k, off + np.maximum(k - IMG_LAG, 0)], 1))
        off += n
    P, Y = np.concatenate(P), np.concatenate(Y)
    if v["img"]: return P, Y, np.concatenate(IM), np.concatenate(IDX)
    return P, Y, None, None

def shift_aug(x, pad=4):
    """Random +-4 px shift (DrQ-style), x: B,C,H,W uint8."""
    B, C, H, W = x.shape
    xp = torch.nn.functional.pad(x.float(), (pad,) * 4, mode="replicate")
    dx, dy = torch.randint(0, 2 * pad + 1, (2,))
    return xp[:, :, dy:dy + H, dx:dx + W]

def train(outdir, variant, epochs=int(os.environ.get("EPOCHS", 30)), seed=int(os.environ.get("SEED", 0))):
    torch.manual_seed(seed); dev = "cuda" if torch.cuda.is_available() else "cpu"
    P, Y, IM, IDX = load_data(outdir, variant); v = VARIANTS[variant]
    net = Student(P.shape[1], img=v["img"]).to(dev)
    net.mu[:] = torch.tensor(P.mean(0)); net.sd[:] = torch.tensor(P.std(0) + 1e-3)
    P, Y = torch.tensor(P, device=dev), torch.tensor(Y, device=dev)
    if v["img"]: IM = torch.tensor(IM).permute(0, 3, 1, 2).contiguous().to(dev); IDX = torch.tensor(IDX, device=dev)
    opt = torch.optim.AdamW(net.parameters(), 3e-4, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs); t0 = time.time()
    for ep in range(epochs):
        perm = torch.randperm(len(P), device=dev); tot = 0.0
        for k in range(0, len(P), 256):
            b = perm[k:k + 256]
            ims = shift_aug(torch.cat([IM[IDX[b, 0]], IM[IDX[b, 1]]], 1)) if v["img"] else None
            loss = ((net(P[b], ims) - Y[b]) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step(); tot += loss.item() * len(b)
        sch.step()
        if ep % 5 == 4 or ep == epochs - 1: print(f"{variant} epoch {ep+1} loss {tot/len(P):.5f} ({time.time()-t0:.0f}s, {len(P)} samples)", flush=True)
    rnd = max(int(os.path.basename(f)[1:].split("_")[0]) for f in glob.glob(os.path.join(outdir, "r*_ep*.npz")))
    path = os.path.join(outdir, f"student_{variant}_r{rnd}.pt")
    torch.save({"sd": net.cpu().state_dict(), "dprop": P.shape[1], "variant": variant}, path); print("saved", path)

def load_student(outdir, variant, rnd=None):
    if rnd is None:
        rnd = max(int(f.rsplit("_r", 1)[1][:-3]) for f in glob.glob(os.path.join(outdir, f"student_{variant}_r*.pt")))
    d = torch.load(os.path.join(outdir, f"student_{variant}_r{rnd}.pt"), weights_only=False)
    net = Student(int(d["dprop"]), img=VARIANTS[variant]["img"]); net.load_state_dict(d["sd"]); net.eval(); return net


# ---------------- evaluation (same 8 partners as evaluate2 / eval_rl) ----------------
def perturb_from_env():
    """Test-time camera changes for the robustness sweep: CAM_DPOS='dx,dy,dz' (m), CAM_YAW, CAM_PITCH (deg),
    IMG_NOISE (pixel std), BRIGHT (scale). HIDE=pot / HIDE=robot1_,gripper1_ hides those bodies in every image."""
    e = os.environ
    return dict(dpos=[float(v) for v in e.get("CAM_DPOS", "0,0,0").split(",")], yaw_deg=float(e.get("CAM_YAW", 0)),
                pitch_deg=float(e.get("CAM_PITCH", 0)), img_noise=float(e.get("IMG_NOISE", 0)), bright=float(e.get("BRIGHT", 1)))

def eval_job(args):
    outdir, variant, pname, n, rnd = args
    torch.set_num_threads(1); sys.modules["__main__"].Policy = Policy
    net = load_student(outdir, variant, rnd); pb = load(BASE_DIR, BASE_TAG, 1)
    env = CamCarry(cams=(CAM,), size=SIZE, **perturb_from_env())
    env.hide_test = tuple(p for p in os.environ.get("HIDE", "").split(",") if p)   # e.g. HIDE=pot or HIDE=robot1_,gripper1_
    rng = np.random.default_rng(7); style = PARTNERS[pname]; res = []
    for k in range(n):
        env.reset(); side = 1 if k % 2 == 0 else -1; A = StudentRunner(net, variant); buf = []
        if style is None: B = Runner(pb, 1, "force", True)      # 'each other': partner is BC-13 arm 1, as for RL-1
        else: B = ArmExpert(env, 1, side=side, rng=rng, **style); B.partner = GraspProxy(env, 0)
        for t in range(T_MAX):
            A.observe(env)
            if not buf: buf = list(A.decide(*A.features(env)))
            aB = B.act(env) if isinstance(B, Runner) else B.act()
            env.step(np.concatenate([binarize(buf.pop(0)), aB]))
            if env.task_success(): break
        res.append((env.task_success(), env.stats["max_tilt_deg"], env.stats["obstacle_hits"] > 0, t))
    return pname, dict(n=n, success=float(np.mean([r[0] for r in res])), tilt=float(np.mean([r[1] for r in res])),
                       hit=float(np.mean([r[2] for r in res])), steps=float(np.mean([r[3] for r in res])))


if __name__ == "__main__":
    from multiprocessing import Pool
    cmd, outdir = sys.argv[1], sys.argv[2]; os.makedirs(outdir, exist_ok=True)
    nproc = int(os.environ.get("NPROC", 20))
    if cmd == "collect":
        rnd, neps = int(sys.argv[3]), int(sys.argv[4]); variant = sys.argv[5] if len(sys.argv) > 5 else "both"
        per = max(1, neps // nproc); jobs = []; e0 = 0
        while e0 < neps:
            k = min(per, neps - e0); jobs.append((outdir, rnd, e0, k, variant, 1000 * rnd + e0 + 17 + 100000 * int(os.environ.get("SEED", 0)))); e0 += k
        t0 = time.time()
        with Pool(min(nproc, len(jobs))) as p: st = sum(p.map(collect_job, jobs), [])
        print(f"round {rnd} ({variant} drives{' ' if rnd else ', teacher drives '}): {len(st)} episodes, success {np.mean(st):.2f}, {time.time()-t0:.0f}s", flush=True)
    elif cmd == "train":
        train(outdir, sys.argv[3])
    elif cmd == "eval":
        variant, n = sys.argv[3], int(sys.argv[4]); rnd = int(sys.argv[5]) if len(sys.argv) > 5 else None
        with Pool(min(nproc, len(PARTNERS))) as p: rows = dict(p.map(eval_job, [(outdir, variant, k, n, rnd) for k in PARTNERS]))
        out = os.path.join(outdir, f"eval_{variant}{os.environ.get('OUTTAG', '')}.json"); json.dump(rows, open(out, "w"), indent=1)
        print(variant, "mean", round(np.mean([v["success"] for v in rows.values()]), 3),
              {k: round(v["success"], 2) for k, v in rows.items()}, flush=True)
