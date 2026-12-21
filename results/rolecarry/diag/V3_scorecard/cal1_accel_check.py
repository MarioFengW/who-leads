"""Quick reference-only diagnostic (zero candidates): compare D5_ACCEL=0.25 vs 0.50 on v3 switch rows
(follower>leader, F>L>F, L>F>L) and check bumpless RoleOracle transition.
"""
from __future__ import annotations
import json, multiprocessing as mp, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import v3  # noqa: E402

def _init_025():
    v3.D5_ACCEL = 0.25
    v3._init()
    # Make RoleOracle bumpless at role switches (initialize geo.driver.v from bar_vel when switching)
    orig_ro = v3.RoleOracle
    class BumplessRO(orig_ro):
        def reset(self, scene):
            super().reset(scene)
            self._prev_lead = None
        def act(self, view):
            p = self.holder["partner"]
            lead = p.leading()
            if self._prev_lead is not None and lead != self._prev_lead:
                bv, bw = self.geo.driver.bar_motion(view)
                self.geo.driver.v = bv.copy()
                self.geo.driver.turn = bw
                self.comply.driver.v = bv.copy()
                self.comply.driver.turn = bw
            self._prev_lead = lead
            return super().act(view)
    v3.RoleOracle = BumplessRO

def main():
    subjects = [
        ("geo", "geo"), ("comply", "comply"), ("role_oracle", "role_oracle"), ("stubborn", "stubborn"),
        ("B640x4_s27", "runs/rolecarry/B640x4_s27/final.pt"),
        ("S2P_s32", "runs/rolecarry/S2P_s32/final.pt"),
        ("S2B_s46", "runs/rolecarry/S2B_s46/final.pt"),
        ("S2I_s40", "runs/rolecarry/S2I_s40/final.pt"),
        ("S2XG_s62", "runs/rolecarry/S2XG_s62/final.pt"),
    ]
    rows = ("follower>leader", "F>L>F", "L>F>L")
    picked = v3._pick_decision_scenes(1, 16, 64)
    jobs = []
    for name, spec in subjects:
        for row in rows:
            for k, t, i, rank, forced in picked:
                if row == "follower>leader":
                    cfg = {"mode": "sw1", "smooth": True, "f1": v3._stratified_sw1(1, 7, k, rank)}
                else:
                    f1, f2 = v3._stratified_sw2(1, 7, k, rank)
                    cfg = {"mode": "sw2", "smooth": True, "f1": f1, "f2": f2}
                for seat in (0, 1):
                    jobs.append(dict(name=name, spec=spec, row=row, task=t, i=i, seat=seat, key=1, pool=64,
                                     rng_seed=7 + 1000 * k + i, forced=forced, v3_cfg=cfg))
    out = HERE / "cal1_accel025.jsonl"
    with ProcessPoolExecutor(64, mp_context=mp.get_context("forkserver"), initializer=_init_025) as ex, open(out, "w") as f:
        for e in ex.map(v3._job, jobs, chunksize=2):
            f.write(json.dumps(e, default=float) + "\n")
    eps = [json.loads(l) for l in open(out)]
    print(f"{'subject':12s} | f2l: kept drp1s auth(dis)  col succ | FLF: kept drp1s col succ rch2 | LFL: kept drp2  col succ rch2")
    for nm, _ in subjects:
        def m(row):
            E = [e for e in eps if e["name"] == nm and e["row"] == row]
            sw1 = [e for e in E if e.get("t_sw1") is not None]
            sw2 = [e for e in E if e.get("t_sw2") is not None]
            kept = 1 - sum(e["outcome"] in ("detach","drop") for e in E)/len(E)
            col = sum(e["outcome"] == "collision" for e in E)/len(E)
            succ = sum(e["success"] for e in E)/len(E)
            d1 = sum(e.get("drop1s_sw1",False) for e in sw1)/len(sw1) if sw1 else float('nan')
            d2 = sum(e.get("drop1s_sw2",False) for e in sw2)/len(sw2) if sw2 else float('nan')
            dis = sum(e.get("dis",0) for e in E)
            auth = sum(e.get("fol",0) for e in E)/dis if dis else float('nan')
            return kept, d1, d2, auth, dis, col, succ, len(sw2)/len(E)
        f2l, flf, lfl = m("follower>leader"), m("F>L>F"), m("L>F>L")
        print(f"{nm:12s} | {f2l[0]:4.2f} {f2l[1]:5.2f} {f2l[3]:4.2f}({f2l[4]:4.0f}) {f2l[5]:4.2f} {f2l[6]:4.2f} | "
              f"{flf[0]:4.2f} {flf[1]:5.2f} {flf[5]:4.2f} {flf[6]:4.2f} {flf[7]:4.2f} | "
              f"{lfl[0]:4.2f} {lfl[2]:5.2f} {lfl[5]:4.2f} {lfl[6]:4.2f} {lfl[7]:4.2f}")

if __name__ == "__main__":
    main()
