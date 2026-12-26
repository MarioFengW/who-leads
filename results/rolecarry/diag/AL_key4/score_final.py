"""The registered key-4 read (PLAN Dec 25), written before any key-4 episode.   score_final.py KEY (1 = dry run)"""
import collections, json, sys
from pathlib import Path
import numpy as np

H = Path(__file__).resolve().parent
sys.path[:0] = [str(H.parent / "V4_eval"), str(H.parent / "AJ_ending")]
import score4 as s4  # noqa: E402
from score4 import P3S, S2IB, V3_ROWS, VALUES, compare, cyc_val, drop, line, mean, shift_at_end  # noqa: E402
from score_p5h import paired, show  # noqa: E402

KEY = int(sys.argv[1])
P5H = [f"P5H_s{k}" for k in (72, 73, 78, 79)]
RIG = ["B640x4_s26", "B640x4_s27"]
END = ("follower", "leader>follower", "F>L>F")
KEYROWS = ("cyc", "intent", "push", "open", "sudden", "hold", "holdrel")
is_ = lambda o: lambda e: e["outcome"] == o  # noqa: E731
ok = lambda e: e["success"]  # noqa: E731
mine = lambda e: e["first"] in ("own", "bar", "robots")  # noqa: E731
eps = 1e-9

E = [json.loads(x) for f in sorted(H.glob(f"key{KEY}_*.jsonl")) for x in open(f)]
bad = [e for e in E if "error" in e]
if bad:
    raise SystemExit(f"{len(bad)} errors, no read. First: {bad[0]['row']} {bad[0]['name']}\n{bad[0]['error'][-600:]}")
assert all(e["key"] == KEY for e in E)
C = [e for e in E if "cond" in e]  # part C
E = [e for e in E if "cond" not in e]
cnt = collections.Counter((e["name"], e["row"]) for e in E)
want = dict.fromkeys((*V3_ROWS, "follower_dec"), 288) | dict(cyc=96, intent=288, push=56, open=960, sudden=432, hold=240, holdrel=240)
if KEY == 4:
    want |= dict(H1=96, H2=96, H3=96)
for n in (*P3S, *P5H, *S2IB):
    for r, k in want.items():
        assert cnt[n, r] == k, (n, r, cnt[n, r], k)
    c = sum(e["name"] == n for e in C)  # an episode that ends before the press has no part C (sense.py)
    assert c % 11 == 0 and c >= 90 * 11, (n, c)
assert all(e["same_before_t0"] for e in C if "same_before_t0" in e)
print(f"KEY {KEY}: {len(E)} episodes + {len(C)} of part C, no errors")
V = [e for e in E if e["row"] in V3_ROWS or e["row"] == "follower_dec"]
K = [e for e in E if e["row"] in KEYROWS]
A180 = [e for e in K if e["row"] == "open" and e["ang"] >= 135]
av = {(e["row"], e["task"], e["i"], e["seat"], e.get("ang")): not mine(e) for e in K if e["name"] == "dodge"}
fault = lambda e: mine(e) and av[(e["row"], e["task"], e["i"], e["seat"], e.get("ang"))]  # noqa: E731
val = lambda k, X: s4.Boot(V, VALUES[k][0], VALUES[k][1], X).value()  # noqa: E731
side = {a: ((val("LEAD", X) + val("TAKE", X)) / 2, val("FOLLOW", X)) for a, X in (("P3S", P3S), ("P5H", P5H), ("S2IB", S2IB), ("comply", ["comply"]), ("B640x4", RIG))}
rise = {a: [h["hint"] < h["intention"] < h["command"] for h in (shift_at_end(K, x) for x in X)] for a, X in (("P3S", P3S), ("P5H", P5H), ("S2IB", S2IB))}


def sensing(a):
    """Part C as in sense.py: point values of the two registered quantities, and the passive rate."""
    T = {(e["name"], e["task"], e["i"], e["seat"], e["cond"], e["feed"]): e for e in C if e["name"].startswith(a + "_s")}
    ks = sorted({k[:4] for k in T})
    g = lambda c, f, q: np.array([T[(*k, c, f)][q] for k in ks], float)  # noqa: E731
    full = g("press", "own", "yielded")
    return dict(n=len(ks), still=float((g("press", "calm both", "yielded") * full).sum() / full.sum()), control=float(g("passive", "other-noise both", "lead").mean() / g("passive", "own", "lead").mean() - 1),
                intact=float(full.mean()), passive=float(g("passive", "own", "yielded").mean()))


print("\n================ Q1. P3S on fresh scenes")
print("gate A1 (leads / follows):", {a: (round(x, 3), round(y, 3)) for a, (x, y) in side.items()})
vs = {n: compare(V, *VALUES["FLF_success"], P3S, X) for n, X in (("comply", ["comply"]), ("B640x4", RIG))}
for n, r in vs.items():
    line(f"F>L>F success, P3S | {n}", r)
cl = {a: compare(V, V3_ROWS, lambda e: e["clean_drop"], X, S2IB) for a, X in (("P3S", P3S), ("P5H", P5H))}
line("clean drops, 8 rows, P3S | S2IB", cl["P3S"])
for a, X in (("P3S", P3S), ("P5H", P5H), ("S2IB", S2IB)):
    h = [shift_at_end(K, x) for x in X]
    print(f"  sideways shift (m) {a:5s}", {k: round(mean(q[k] for q in h), 3) for k in h[0]}, "rises in", sum(rise[a]), "of 4 seeds")
SE = {a: sensing(a) for a in ("P3S", "P5H", "S2IB")}
for a, r in SE.items():
    print(f"  part C {a:5s}", {k: round(v, 3) for k, v in r.items()})
Q1 = {
    "a. does both roles": min(side["P3S"]) >= 0.5,
    "b. F>L>F better than one-role agents": all(r["ci"][0] > 0 for r in vs.values()),
    "c. clean drops <= 0.03": cl["P3S"]["a"] <= 0.03 + eps,
    "d. hint < intention < command, 4 seeds": all(rise["P3S"]),
    "e. adapts through what it feels": SE["P3S"]["still"] <= 0.20 + eps and SE["P3S"]["control"] >= -0.10 - eps,
}
for k, v in Q1.items():
    print(f"  {'STANDS' if v else 'FAILS '}  {k}")


def a5(A, B):
    m = compare(V, *VALUES["FLF_success"], A, B)
    line("F>L>F success", m)
    P = {k: compare(K, ("cyc",), cyc_val(k), A, B, level=1 - 0.05 / 3) for k in ("yield_s", "back_s", "peak")}
    for k, r in P.items():
        line(k, r, "98.3%")
    if abs(m["diff"]) > 0.05 and not m["ci"][0] <= 0 <= m["ci"][1]:
        return "better on the main score" if m["diff"] > 0 else "worse on the main score"
    b, w = sum(r["ci"][1] < 0 for r in P.values()), sum(r["ci"][0] > 0 for r in P.values())  # lower is better
    return "better on the profile" if b and not w else "worse on the profile" if w and not b else "trade-off" if b and w else "tie"


print("\n================ Q2. P3S against S2IB (rule A5)")
print("  => P3S is:", a5(P3S, S2IB))

print("\n================ Q3. P5H against P3S, seeds paired by parent")
t = show("success, 3 rows", paired(V, END, ok, P5H, P3S))
flf = show("F>L>F success", paired(V, ("F>L>F",), ok, P5H, P3S))
fol = show("FOLLOW_strong", paired(V, *VALUES["FOLLOW"], P5H, P3S))
col = show("collisions, 8 v3 rows", paired(V, V3_ROWS, is_("collision"), P5H, P3S))
cln = show("clean drops, 8 v3 rows", paired(V, V3_ROWS, lambda e: e["clean_drop"], P5H, P3S))
own = show("avoidable own fault", paired(K, ("push", "hold", "holdrel"), fault, P5H, P3S))
opn = show("opening drops, 135 / 180 deg", paired(A180, ("open",), is_("detach"), P5H, P3S))
Q3 = {
    "success over 3 rows higher, interval above 0": t["ci"][0] > 0,
    "F>L>F at most 0.03 lower": flf["diff"] >= -0.03 - eps,
    "gate A1": min(side["P5H"]) >= 0.5,
    "FOLLOW_strong at most 0.05 lower": fol["diff"] >= -0.05 - eps,
    "collisions at most 0.03 higher": col["diff"] <= 0.03 + eps,
    "clean drops at most 0.01 higher": cln["diff"] <= 0.01 + eps,
    "own fault at most 0.03 higher": own["diff"] <= 0.03 + eps,
    "opening drops at most 0.05 higher": opn["diff"] <= 0.05 + eps,
    "hint < intention < command in every seed": all(rise["P5H"]),
}
for k, v in Q3.items():
    print(f"  {'PASS' if v else 'FAIL'}  {k}")
print("  => final policy:", "P5H" if all(Q3.values()) else "P3S")

print("\n================ REPORTED, NO VERDICT")
ARM = (("P3S", P3S), ("P5H", P5H), ("S2IB", S2IB), ("comply", ["comply"]), ("B640x4", RIG))
print("success by row (follower rows) and all outcomes")
for r in (*V3_ROWS, "follower_dec"):
    for a, X in ARM:
        Y = [e for e in V if e["row"] == r and e["name"] in X]
        print(f"  {r:16s} {a:7s}", " ".join(f"{o} {drop([]) if not Y else mean(e['outcome'] == o for e in Y):.3f}" for o in ("success", "timeout", "collision", "detach")), f"clean {mean(e['clean_drop'] for e in Y):.3f}")
print("held-out styles")
if KEY == 4:
    for r in ("H1", "H2", "H3"):
        for a, X in (*ARM[:4], ("dodge", ["dodge"]), ("key_oracle", ["key_oracle"])):
            Y = [e for e in E if e["row"] == r and e["name"] in X]
            print(f"  {r} {a:10s} n {len(Y):4d}", f"success {mean(ok(e) for e in Y):.3f}" if r == "H1" else "success not scored", f"clean drops {mean(e['clean_drop'] for e in Y):.3f} contact drops {mean(e['contact_drop'] for e in Y):.3f} | first contact own/bar {mean(mine(e) for e in Y):.3f} partner {mean(e['first'] == 'partner' for e in Y):.3f}")
        for n, B in (("S2IB", S2IB), ("P5H", P5H)):
            line(f"{r} clean drops, P3S | {n}", compare(E, (r,), lambda e: e["clean_drop"], P3S, B))
        if r == "H1":
            line("H1 success, P3S | S2IB", compare(E, (r,), ok, P3S, S2IB))
            line("H1 success, P3S | P5H", compare(E, (r,), ok, P3S, P5H))
print("P5H against S2IB (rule A5)")
print("  => P5H is:", a5(P5H, S2IB))
s4.load = lambda *n: [e for e in K if e["name"] in ("ideal", "comply", "copy0.12", "key_oracle0.12")]  # references of this key
D = [e for e in K if e["name"] in ("comply", "dodge")]
for B in (S2IB, P5H):
    s4.read_v3(V, P3S, B, 2000)
    s4.read_keys(K, D, P3S, B, 2000)
