"""Wave-1 read with the stage-2 rule of PLAN Dec 21 00:20 (A primary, margin max(0.05, 2 SE),
SE = max(seed-spread SE, pooled binomial SE); guardrails: bar kept with a detouring strong
leader >= 0.85, yield resistance in the 1-3 s window <= 0.02; seed means)."""

import json
import math
import statistics as st
import sys

sys.path.insert(0, "results/rolecarry/diag/Q_scorecard")
from calib import score2  # noqa: E402

D = "results/rolecarry/diag/Q_scorecard/"
S = score2(D + "eps_W1.jsonl", D + "eps2_W1.jsonl") | score2(
    D + "eps_S2P_s32.jsonl", D + "eps2_S2P_s32.jsonl"
) | score2(D + "eps_S2P_s33.jsonl", D + "eps2_S2P_s33.jsonl")
ARMS = {
    "pilot (control)": ["S2P_s32", "S2P_s33"],
    "W1-idle": ["S2I_s40", "S2I_s41"],
    "W1-notake": ["S2N_s42", "S2N_s43"],
    "W1-warm": ["S2W_s44", "S2W_s45"],
}


def comp(r):  # A's binding component and its episode count per seed
    return ("LEAD_side", 192) if r["LEAD_side"] <= r["FOLLOW_strong"] else ("FOLLOW_strong", 96)


def summary(names):
    rs = [S[n] for n in names]
    A = [r["A"] for r in rs]
    binv = sum(r["A"] * (1 - r["A"]) / comp(r)[1] for r in rs) / len(rs) ** 2
    return dict(
        A=st.mean(A),
        A_seeds=A,
        var=st.variance(A),
        binvar=binv,
        LEAD=st.mean(r["LEAD_side"] for r in rs),
        FOLLOW=st.mean(r["FOLLOW_strong"] for r in rs),
        kept=st.mean(r["detour_strong"]["kept"] for r in rs),
        kept_seeds=[r["detour_strong"]["kept"] for r in rs],
        res13=st.mean(r["follower>leader"]["resist_by_lead_time"][1] for r in rs),
        res13_seeds=[r["follower>leader"]["resist_by_lead_time"][1] for r in rs],
    )


C = summary(ARMS["pilot (control)"])
for arm, names in ARMS.items():
    s = summary(names)
    line = (
        f"{arm:16s} A {s['A']:.3f} {s['A_seeds']} LEAD_side {s['LEAD']:.3f} FOLLOW {s['FOLLOW']:.3f}"
        f" | kept {s['kept']:.2f} {s['kept_seeds']} res1-3s {s['res13']:.4f} {s['res13_seeds']}"
    )
    print(line)
    if arm.startswith("pilot"):
        continue
    se_seed = math.sqrt(s["var"] / 2 + C["var"] / 2)
    se_bin = math.sqrt(s["binvar"] + C["binvar"])
    thr = max(0.05, 2 * max(se_seed, se_bin))
    d = s["A"] - C["A"]
    guard = s["kept"] >= 0.85 and s["res13"] <= 0.02
    print(
        f"{'':16s} diff {d:+.3f} SE seed {se_seed:.3f} bin {se_bin:.3f} thr {thr:.3f} -> "
        f"{'beats control on A' if d > thr else 'no'}; guardrails {'pass' if guard else 'FAIL'}"
        f" | weak-side change: LEAD {s['LEAD'] - C['LEAD']:+.3f} FOLLOW {s['FOLLOW'] - C['FOLLOW']:+.3f}"
    )
