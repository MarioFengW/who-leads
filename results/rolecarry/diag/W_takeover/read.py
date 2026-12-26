"""Tables for switch.py (report-only)."""

import json
import statistics as st
from collections import Counter, defaultdict
from pathlib import Path

H = Path(__file__).resolve().parent
Q = H.parent / "Q_scorecard"
E = [json.loads(x) for f in ("A1", "A2", "B1") for x in open(H / f"{f}.jsonl")]
G = defaultdict(list)
for e in E:
    G[e["name"], e["mode"]].append(e)
ref, same, tot = {}, 0, 0
for n in {e["name"] for e in E}:
    f = Q / f"eps_{n}.jsonl"
    if f.exists():
        ref |= {(n, r["task"], r["i"], r["seat"]): r["outcome"] for r in map(json.loads, open(f))
                if r["row"] == "follower>leader"}  # fmt: skip
for e in E:
    k = (e["name"], e["task"], e["i"], e["seat"])
    if e["mode"] == "reg" and k in ref:
        tot, same = tot + 1, same + (ref[k] == e["outcome"])
print(f"reg vs scorecard outcomes: {same}/{tot} identical")
hdr = (
    "name mode | switched/n | left@switch med [q1,q3] | <0.3m@switch | drop<1s of all, of switched"
)
print(hdr, "| success after switch | in window | res1-3 (near share)")
CAND = ("S2G_", "S2IB", "S2GB")
for (n, m), es in sorted(G.items()):
    sw = [e for e in es if "t_sw" in e]
    d = [e for e in sw if e["outcome"] == "detach" and e["time"] - e["t_sw"] <= 1.05]
    lf = sorted(e["left"] for e in sw)
    c = sum(e["cnt"][1] for e in es)
    res, near = sum(e["res"][1] for e in es) / max(c, 1), sum(e.get("near", 0) for e in es)
    show = f"{res:.4f} ({near / max(c, 1):.2f})"
    if m not in ("reg",) and n.startswith(CAND):
        show = "withheld"
    print(
        f"{n:11s} {m:7s}| {len(sw):2d}/{len(es)} | {st.median(lf):.2f}"
        f" [{lf[len(lf) // 4]:.2f},{lf[3 * len(lf) // 4]:.2f}]"
        f" | {sum(e['d_sw'] < 0.3 for e in sw) / len(sw):.2f} | {len(d) / len(es):.2f} "
        f"{len(d) / len(sw):.2f} | {sum(e['outcome'] == 'success' for e in sw) / len(sw):.2f}"
        f" | {sum(e['cnt'][1] > 0 for e in es):2d} | {show}"
    )
print(
    "\ntrace around the switch, mean over switched episodes (reg): t, speed m/s, learner cmd"
    " along v, partner cmd along v, max wrist |F|"
)
for n in ("S2GB_s60", "S2IB_s52", "S2B_s46", "role_oracle"):
    for m in ("reg", "smooth"):
        by = defaultdict(list)
        for e in G[n, m]:
            if e.get("d_sw", 0) > 0.3:
                for r in e["trace"]:
                    by[round(r[0] / 0.04)].append(r)
        print(n, m, " ".join(
            f"[{k * .04:+.2f}: " + " ".join(f"{st.mean(r[j] for r in by[k]):.2f}" for j in (1, 2, 3, 4)) + "]"
            for k in (-2, 0, 2, 4, 6, 8, 10, 15, 24) if by[k]))  # fmt: skip
print("\nspeed at the switch vs drop (reg, away from goal): speed bin -> drop share (n)")
for g in (("S2GB_s60", "S2GB_s61"), ("S2IB_s52", "S2IB_s53"), ("S2G_s50", "S2G_s51"),
          ("S2B_s46", "S2B_s47"), ("role_oracle",)):  # fmt: skip
    b = defaultdict(list)
    for n in g:
        for e in G[n, "reg"]:
            if "t_sw" in e and e["trace"]:
                v = min(e["trace"], key=lambda r: abs(r[0]))[1]
                b[min(int(v / 0.1), 4)].append(
                    e["outcome"] == "detach" and e["time"] - e["t_sw"] <= 1.05
                )
    print(
        g[0][:-4],
        {f"{k / 10:.1f}+": f"{sum(x) / len(x):.2f} ({len(x)})" for k, x in sorted(b.items())},
    )
print(Counter(e["mode"] for e in E))
