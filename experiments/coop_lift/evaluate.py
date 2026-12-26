"""Evaluate per-arm policies: paired with each other, and paired with scripted partners
of styles never seen in the demos (slow, fast, late start)."""
import os, sys, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from coop_env import CoopCarry
from expert import ArmExpert
from bc import select, H, Policy  # Policy needed to unpickle saved models
import json
EXEC = 5   # execute 5 of 10 predicted steps, then replan

class Runner:
    def __init__(self, pol, arm, mode, side):
        self.pol, self.arm, self.mode, self.side = pol, arm, mode, side; self.buf = []
    def act(self, env):
        if not self.buf:
            o = select(env.obs_for(self.arm, "force+partner"), self.mode)
            if self.side is not None: o = np.concatenate([o, [self.side]])
            with torch.no_grad(): ch = self.pol(torch.tensor(o, dtype=torch.float32)[None])[0].numpy()
            self.buf = list(ch[:EXEC])
        a = self.buf.pop(0).copy(); a[6] = 1.0 if a[6] > 0 else -1.0; return a

def episode(env, makeA, makeB, T=450):
    env.reset(); A = makeA(env); B = makeB(env)
    for t in range(T):
        aA = A.act(env) if isinstance(A, Runner) else A.act()
        aB = B.act(env) if isinstance(B, Runner) else B.act()
        env.step(np.concatenate([aA, aB]))
        if env.task_success(): break
    return env.task_success(), env.stats["route"], env.stats["max_tilt_deg"], env.stats["obstacle_hits"] > 0

def evaluate(polA, polB, mode, use_side, n=20, partners=None, seed=0):
    rng = np.random.default_rng(seed); env = CoopCarry(); rows = {}
    partners = partners or {"each other": None, "scripted slow (0.5x)": dict(speed=0.5),
                            "scripted fast (1.7x)": dict(speed=1.7), "scripted late start (+30)": dict(delay=30)}
    for pname, style in partners.items():
        res = []
        for k in range(n):
            side = 1 if k % 2 == 0 else -1
            s = side if use_side else None
            mkA = lambda e: Runner(polA, 0, mode, s)
            if style is None: mkB = lambda e: Runner(polB, 1, mode, s)
            else: mkB = lambda e: ArmExpert(e, 1, side=side, rng=rng, **style)
            res.append(episode(env, mkA, mkB))
        rows[pname] = dict(n=n, success=float(np.mean([r[0] for r in res])), hit=float(np.mean([r[3] for r in res])),
                           tilt=float(np.mean([r[2] for r in res])), routes=[int(r[1]) for r in res])
    return rows

CONFIGS = [("blind", False), ("blind", True), ("force", True), ("partner", True), ("force", False)]

def run_config(args):
    d, n, mode, side = args
    torch.set_num_threads(1)
    sys.modules['__main__'].Policy = Policy   # models were pickled from bc.py run as __main__
    tag = f"{mode}{'_side' if side else ''}"
    A = torch.load(os.path.join(d, f"{tag}_arm0.pt"), weights_only=False)
    B = torch.load(os.path.join(d, f"{tag}_arm1.pt"), weights_only=False)
    return tag, evaluate(A, B, mode, side, n)

if __name__ == "__main__":
    from multiprocessing import Pool
    d = sys.argv[1]; n = int(sys.argv[2]) if len(sys.argv) > 2 else 20
    with Pool(4) as p:
        results = dict(p.map(run_config, [(d, n, m, s) for m, s in CONFIGS]))
    json.dump(results, open(os.path.join(d, "eval_results.json"), "w"), indent=1)
    for tag, rows in results.items():
        print(tag, {k: f"{v['success']:.2f} (hit {v['hit']:.2f}, tilt {v['tilt']:.0f})" for k, v in rows.items()}, flush=True)
