"""Phase 8 step 1: how fast can we simulate with camera images? Prints sim steps/s.
Usage: MUJOCO_GL=egl python cam_bench.py [STEPS] [NPROC list e.g. 1,8,20]"""
import os, sys, time, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

def run(cfg):
    cams, size, steps, every = cfg
    from coop_env import CoopCarry
    from cam_env import CamCarry
    from expert import ArmExpert
    e = CamCarry(cams=cams, size=size) if cams else CoopCarry()
    e.reset(); A = ArmExpert(e, 0, side=1); B = ArmExpert(e, 1, side=1); A.partner, B.partner = B, A
    t0 = time.time(); n = 0
    while n < steps:
        o, *_ = e.step(np.concatenate([A.act(), B.act()])); n += 1
        if cams and n % every == 0: ims = [e.render_cam(c) for c in cams]
        if e.task_success() or e.timestep >= 450:
            e.reset(); A = ArmExpert(e, 0, side=1); B = ArmExpert(e, 1, side=1); A.partner, B.partner = B, A
    dt = time.time() - t0
    if cams:   # sanity: image is not noise (mean/std of a frame)
        im = ims[0]; ok = f"img mean {im.mean():.0f} std {im.std():.0f}"
    else: ok = ""
    return n / dt, ok

if __name__ == "__main__":
    from multiprocessing import Pool
    steps = int(sys.argv[1]) if len(sys.argv) > 1 else 600
    nprocs = [int(x) for x in (sys.argv[2] if len(sys.argv) > 2 else "1,8,20").split(",")]
    print("MUJOCO_GL =", os.environ.get("MUJOCO_GL"), flush=True)
    for cams, size, every in [((), 0, 1), (("head0",), 84, 5), (("head0",), 84, 1), (("head0",), 128, 5), (("head0", "robot0_eye_in_hand"), 84, 5)]:
        for npr in nprocs:
            with Pool(npr) as p: r = p.map(run, [(cams, size, steps, every)] * npr)
            print(f"cams={','.join(cams) or 'none':28s} size={size:3d} every={every} procs={npr:2d}  per-proc {np.mean([x[0] for x in r]):6.1f} steps/s  total {sum(x[0] for x in r):7.1f} steps/s  {r[0][1]}", flush=True)
