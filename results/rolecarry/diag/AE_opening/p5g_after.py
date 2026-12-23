"""P5G, exploratory (Dec 23, after the registered read): when do the opening drops happen, and are the weaker tap response and the
sudden-change drops more than chance?"""
import collections, json, sys
from pathlib import Path
import numpy as np

H = Path(__file__).resolve().parent
sys.path.insert(0, str(H.parent / "V4_eval"))
from score4 import P3S, compare, line, load, mean, reached  # noqa: E402

P5F, P5G = [f"P5F_s{k}" for k in (90, 91, 92, 93)], [f"P5G_s{k}" for k in (94, 95, 96, 97)]
O = load("../AE_opening/open48_now", "../AE_opening/open48_p5g")
K = load("cand_keys", "p5f_keys", "p5g_keys")
print("OPENING 48 scenes: share of episodes dropped, by time after the press")
for a, X in (("P3S", P3S), ("P5F", P5F), ("P5G", P5G)):
    Y = [e for e in O if e["name"] in X]
    T = np.array([e["time"] - e["onset"] if e["outcome"] == "detach" else 99 for e in Y])
    print(f"  {a}", " ".join(f"{lo}-{hi}s {np.mean((T >= lo) & (T < hi)):.3f}" for lo, hi in ((-1, 0.8), (0.8, 1.6), (1.6, 2.4), (2.4, 9))), "median", round(float(np.median(T[T < 99])), 2))
print("OPENING by task:", {a: {t: round(mean(e["outcome"] == "detach" for e in O if e["name"] in X and e["task"] == t), 3) for t in ("T1", "T4", "T8")} for a, X in (("P3S", P3S), ("P5F", P5F), ("P5G", P5G))})
# tap response: each episode minus the same episode without a press
B = {(e["name"], e["task"], e["i"], e["seat"]): e for e in K if e["row"] == "intent" and e["kind"] == "none"}
def rel(e):
    z = B[(e["name"], e["task"], e["i"], e["seat"])]
    if not e.get("shift") or not z.get("shift"):
        return None
    n = min(len(e["shift"]), len(z["shift"]))
    return e["shift"][n - 1] - z["shift"][n - 1]
for k in ("hint", "intention", "command"):
    Q = [e for e in K if e["row"] == "intent" and e["kind"] == k]
    for b, X in (("P3S", P3S), ("P5F", P5F)):
        line(f"shift {k}: P5G - {b}", compare(Q, ("intent",), rel, P5G, X))
S = [e for e in reached([e for e in K if e["row"] == "sudden"])]
for ev in ("rev", "side", "brake"):
    for c in (0.25, 0.5):
        Q = [e for e in S if e["ev"] == ev and e["acc"] == c]
        try:
            line(f"sudden {ev}@{c}: P5G - P3S", compare(Q, ("sudden",), lambda e: e["outcome"] == "detach", P5G, P3S))
        except AssertionError:
            print("  sudden", ev, c, "different scenes reached:", collections.Counter(e["name"] for e in Q))
