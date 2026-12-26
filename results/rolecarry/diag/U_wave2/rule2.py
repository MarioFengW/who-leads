"""Wave-2 read with the stage-2 rule of PLAN Dec 21 00:20 / 04:40.

A seed mean, margin max(0.05, 2 SE), SE = max(seed-spread SE, pooled binomial SE);
guardrails (seed means): bar kept with a detouring strong leader >= 0.85, yield
resistance in the 1-3 s window <= 0.02.  Arms that are still missing seeds are shown
per seed only.  Usage: rule2.py  (reads every eps_/eps2_ pair it finds)."""

import json
import math
import os
import statistics as st
import sys

sys.path.insert(0, "results/rolecarry/diag/Q_scorecard")
from calib import score2  # noqa: E402

D = "results/rolecarry/diag/Q_scorecard/"
ARMS = {
    "pilot": ["S2P_s32", "S2P_s33"],
    "W1-idle (4 seeds)": ["S2I_s40", "S2I_s41", "S2I_s56", "S2I_s57"],
    "W1-warm": ["S2W_s44", "S2W_s45"],
    "S2B (pilot x4)": ["S2B_s46", "S2B_s47"],
    "S2G (idle+final)": ["S2G_s50", "S2G_s51"],
    "S2IB (idle x4)": ["S2IB_s52", "S2IB_s53"],
    "S2X (warm+std0.6)": ["S2X_s54", "S2X_s55"],
    "S2GB (final x4)": ["S2GB_s60", "S2GB_s61"],
    "S2XG (explore+final)": ["S2XG_s62", "S2XG_s63"],
    "S2IB (4 seeds)": ["S2IB_s52", "S2IB_s53", "S2IB_s66", "S2IB_s67"],
    "S2GB (4 seeds)": ["S2GB_s60", "S2GB_s61", "S2GB_s64", "S2GB_s65"],
}
CONTROL = {
    "S2B (pilot x4)": "pilot",
    "S2G (idle+final)": "W1-idle (4 seeds)",
    "S2IB (idle x4)": "W1-idle (4 seeds)",
    "S2X (warm+std0.6)": "W1-idle (4 seeds)",
    "S2GB (final x4)": "S2G (idle+final)",
    "S2XG (explore+final)": "S2X (warm+std0.6)",
    "W1-idle (4 seeds)": "pilot",
    "S2IB (4 seeds)": "W1-idle (4 seeds)",  # PLAN Dec 21 11:53
    "S2GB (4 seeds)": "S2G (idle+final)",  # PLAN Dec 21 11:53
}
S = {}
SRC = {}
for names in ARMS.values():
    for n in names:
        if n in S:
            continue
        a, b = D + f"eps_{n}.jsonl", D + f"eps2_{n}.jsonl"
        if n.startswith(("S2I_s4", "S2W", "S2N")):
            a, b = D + "eps_W1.jsonl", D + "eps2_W1.jsonl"
        if os.path.exists(a) and os.path.exists(b):
            S |= {k: v for k, v in score2(a, b).items() if k == n}
            SRC[n] = a


def drop1s(path, name):
    """Report-only (PLAN Dec 21 06:50): share of follower>leader episodes that end in a detach
    within 1 s of the partner taking the lead (the 1-3 s resistance window never sees them)."""
    E = [
        e
        for e in map(json.loads, open(path))
        if e["name"] == name and e["row"] == "follower>leader"
    ]
    k = sum(e["outcome"] == "detach" and sum(e["cnt"]) > 0 and e["cnt"][1] == 0 for e in E)
    return k / len(E)



def comp(r):
    return ("LEAD_side", 192) if r["LEAD_side"] <= r["FOLLOW_strong"] else ("FOLLOW_strong", 96)


def summary(names):
    rs = [S[n] for n in names if n in S]
    if not rs:
        return None
    A = [r["A"] for r in rs]
    return dict(
        n=len(rs),
        names=[n for n in names if n in S],
        A=st.mean(A),
        A_seeds=[round(a, 3) for a in A],
        var=st.variance(A) if len(A) > 1 else float("nan"),
        binvar=sum(r["A"] * (1 - r["A"]) / comp(r)[1] for r in rs) / len(rs) ** 2,
        LEAD=st.mean(r["LEAD_side"] for r in rs),
        FOLLOW=st.mean(r["FOLLOW_strong"] for r in rs),
        kept=st.mean(r["detour_strong"]["kept"] for r in rs),
        kept_seeds=[round(r["detour_strong"]["kept"], 2) for r in rs],
        res13=st.mean(r["follower>leader"]["resist_by_lead_time"][1] for r in rs),
        res13_seeds=[round(r["follower>leader"]["resist_by_lead_time"][1], 3) for r in rs],
    )


for n, r in sorted(S.items()):
    print(
        f"{n:10s} LEAD {r['follower']['success']:.2f} TAKE {r['leader>follower']['success']:.2f}"
        f" LEAD_side {r['LEAD_side']:.3f} FOLLOW_strong {r['FOLLOW_strong']:.3f} A {r['A']:.3f}"
        f" kept {r['detour_strong']['kept']:.2f}"
        f" res1-3s {r['follower>leader']['resist_by_lead_time'][1]:.3f}"
        f" drop<1s {drop1s(SRC[n], n):.2f}"
    )
print()
SM = {a: summary(ns) for a, ns in ARMS.items()}
for arm, s in SM.items():
    if s is None:
        print(f"{arm:20s} (no seeds yet)")
        continue
    print(
        f"{arm:20s} n={s['n']} A {s['A']:.3f} {s['A_seeds']} LEAD_side {s['LEAD']:.3f}"
        f" FOLLOW {s['FOLLOW']:.3f} | kept {s['kept']:.2f} {s['kept_seeds']}"
        f" res1-3s {s['res13']:.4f} {s['res13_seeds']}"
    )
    c = SM.get(CONTROL.get(arm, ""))
    if c is None or s["n"] < 2 or s["n"] < len(ARMS[arm]):
        continue
    se_seed = math.sqrt(s["var"] / s["n"] + c["var"] / c["n"])
    se_bin = math.sqrt(s["binvar"] + c["binvar"])
    thr = max(0.05, 2 * max(se_seed, se_bin))
    d = s["A"] - c["A"]
    guard = s["kept"] >= 0.85 and s["res13"] <= 0.02
    print(
        f"{'':20s} vs {CONTROL[arm]} (n={c['n']}): diff {d:+.3f} SE seed {se_seed:.3f}"
        f" bin {se_bin:.3f} thr {thr:.3f} -> {'BEATS' if d > thr else 'no'};"
        f" guardrails {'pass' if guard else 'FAIL'}"
        f" | LEAD {s['LEAD'] - c['LEAD']:+.3f} FOLLOW {s['FOLLOW'] - c['FOLLOW']:+.3f}"
    )
