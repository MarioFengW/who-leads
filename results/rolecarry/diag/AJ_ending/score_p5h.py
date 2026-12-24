"""The registered read of P5H (PLAN Dec 23, 23:18), written before any P5H run ended.   score_p5h.py [dry]
"dry" puts S2GB in P5H's and S2IB in P5C's place to test the code. Seeds are paired by parent, scenes are drawn within task."""
import json, sys
from pathlib import Path
import numpy as np

H = Path(__file__).resolve().parent
sys.path.insert(0, str(H.parent / "V4_eval"))
from score4 import P3S, S2IB, V3_ROWS, VALUES, load, read_keys, read_v3, shift_at_end  # noqa: E402

dry = sys.argv[1:] == ["dry"]
A = [f"S2GB_s{k}" for k in (60, 61, 64, 65)] if dry else [f"P5H_s{k}" for k in (72, 73, 78, 79)]
C = S2IB if dry else [f"P5C_s{k}" for k in (72, 73, 78, 79)]
TAG = "dry" if dry else "p5h"
END = ("follower", "leader>follower", "F>L>F")
fails = lambda o: lambda e: e["outcome"] == o  # noqa: E731


def shards(name):
    return [e for k in range(20) if (H / f"{name}_{k}.json").exists() for e in json.loads((H / f"{name}_{k}.json").read_text())]


def table(E, rows, f, names):
    S, N, ix = {}, {}, {n: k for k, n in enumerate(names)}
    for e in E:
        if e["row"] in rows and e["name"] in ix:
            v = f(e)
            if v is not None:
                c = (e["task"], e["i"])
                S.setdefault(c, np.zeros(4))[ix[e["name"]]] += float(v)
                N.setdefault(c, np.zeros(4))[ix[e["name"]]] += 1
    c = sorted(S)
    return c, np.array([S[x] for x in c]), np.array([N[x] for x in c])


def paired(E, rows, f, X, Y, draws=4000):
    """X - Y; seed k of X belongs to seed k of Y; the same scenes and the same seeds are drawn for both."""
    c, sx, nx = table(E, rows, f, X)
    c2, sy, ny = table(E, rows, f, Y)
    assert c == c2 and (nx.sum(0) > 0).all() and (ny.sum(0) > 0).all()
    g = [[k for k, x in enumerate(c) if x[0] == t] for t in sorted({x[0] for x in c})]
    val = lambda s, n, i, q: float(np.mean((s[i].sum(0) / n[i].sum(0))[q]))  # noqa: E731
    a = list(range(len(c)))
    rng, d = np.random.default_rng(0), []
    for _ in range(draws):
        i = np.concatenate([rng.choice(x, len(x)) for x in g])
        q = rng.integers(0, 4, 4)
        d.append(val(sx, nx, i, q) - val(sy, ny, i, q))
    q = [0, 1, 2, 3]
    r = dict(a=val(sx, nx, a, q), b=val(sy, ny, a, q), ci=np.nanpercentile(d, [2.5, 97.5]), sa=sx.sum(0) / nx.sum(0), sb=sy.sum(0) / ny.sum(0))
    return r | {"diff": r["a"] - r["b"]}


def show(n, r):
    print(f"  {n:46s} {r['a']:.3f} vs {r['b']:.3f}  diff {r['diff']:+.3f} [{r['ci'][0]:+.3f}, {r['ci'][1]:+.3f}]  seeds {r['sa'].round(3).tolist()} | {r['sb'].round(3).tolist()}")
    return r


if __name__ == "__main__":
    B = shards(f"{TAG}_end")  # the 144-scene rows: P5H, P5C and P3S again
    for n in (*A, *C, *P3S):
        assert sum(e["name"] == n for e in B) == 864, n
    old = {(e["name"], e["row"], e["task"], e["i"], e["seat"]): e["outcome"] for e in shards("base") if e["variant"] == "own"}
    same = [old[e["name"], e["row"], e["task"], e["i"], e["seat"]] == e["outcome"] for e in B if e["name"] in P3S]
    print(f"P3S on the 144 scenes as measured before: {sum(same)} of {len(same)}")
    assert all(same) and len(same) == 3456
    V = load("cand_v3") + ([json.loads(x) for k in range(3) for x in open(H.parent / f"AI_flf/final_{k}.jsonl")] if dry else load("p5h_v3"))
    K = load("cand_keys", f"{TAG}_keys")
    O = [e for f in ("open48_now", f"open48_{TAG}") for e in load(f"../AE_opening/{f}")]
    D = load("cal_hold")
    for n in (*A, *P3S):
        assert sum(e["name"] == n for e in O) == 384 and sum(e["name"] == n and e["row"] in V3_ROWS for e in V) == 768, n
    if not dry:
        read_v3(V, A, P3S, 2000)
    read_keys(K, D, A, P3S, 2000)
    av = {(e["row"], e["task"], e["i"], e["seat"], e.get("ang")): e["first"] not in ("own", "bar", "robots") for e in D if e["name"] == "dodge"}
    fault = lambda e: e["first"] in ("own", "bar", "robots") and av[(e["row"], e["task"], e["i"], e["seat"], e.get("ang"))]  # noqa: E731
    ok = lambda e: e["success"]  # noqa: E731
    print(f"\nREGISTERED READ: {'S2GB / S2IB (dry run)' if dry else 'P5H / P5C'} / P3S, seeds paired by parent")
    t = show("target: success, 3 rows, 144 scenes, vs control", paired(B, END, fails("success"), A, C))
    flf = show("F>L>F success, 144 scenes, vs P3S", paired(B, ("F>L>F",), fails("success"), A, P3S))
    lead = [show(f"gate: {r}, vs P3S", paired(V, (r,), ok, A, P3S)) for r in ("follower", "leader>follower")]
    fol = show("FOLLOW_strong, vs P3S", paired(V, *VALUES["FOLLOW"], A, P3S))
    col = show("collisions, 8 v3 rows, vs P3S", paired(V, V3_ROWS, fails("collision"), A, P3S))
    cln = show("clean drops, 8 v3 rows, vs P3S", paired(V, V3_ROWS, lambda e: e["clean_drop"], A, P3S))
    own = show("avoidable own fault, vs P3S", paired(K, ("push", "hold", "holdrel"), fault, A, P3S))
    opn = show("opening drops, 48 scenes, vs P3S", paired(O, ("open",), fails("detach"), A, P3S))
    I = [shift_at_end(K, x) for x in A]
    eps = 1e-9
    target = t["diff"] >= 0.04 - eps and t["ci"][0] > 0
    keeps = {
        "F>L>F at most 0.03 lower": flf["diff"] >= -0.03 - eps,
        "gate A1, leads and follows >= 0.5": (lead[0]["a"] + lead[1]["a"]) / 2 >= 0.5 and fol["a"] >= 0.5,
        "FOLLOW_strong at most 0.05 lower": fol["diff"] >= -0.05 - eps,
        "collisions at most 0.03 higher": col["diff"] <= 0.03 + eps,
        "clean drops at most 0.01 higher": cln["diff"] <= 0.01 + eps,
        "own fault at most 0.03 higher": own["diff"] <= 0.03 + eps,
        "opening drops at most 0.05 higher": opn["diff"] <= 0.05 + eps,
        "hint < intention < command in every seed": all(h["hint"] < h["intention"] < h["command"] for h in I),
    }
    print(f"  {'PASS' if target else 'FAIL'}  target: at least 0.04 higher, interval above 0")
    for k, v in keeps.items():
        print(f"  {'PASS' if v else 'FAIL'}  keep: {k}")
    keep = all(keeps.values())
    print("  =>", "candidate for key 4 (the user decides)" if target and keep else "trade-off, not promoted" if target else "target missed: diagnose, no tuning")

    print("\nREPORTED, NO VERDICT")
    show("control vs P3S: success, 3 rows (longer training?)", paired(B, END, fails("success"), C, P3S))
    show("new vs P3S: success, 3 rows", paired(B, END, fails("success"), A, P3S))
    for r in END:
        show(f"new vs control: success, {r}", paired(B, (r,), fails("success"), A, C))
    for n, f in (("timeouts within 1.5 m", lambda e: e["outcome"] == "timeout" and e["d_end"] < 1.5), ("crawl s per episode", lambda e: e["crawl_s"]), ("collisions", fails("collision")), ("drops", fails("detach"))):
        show(f"new vs control, 3 rows: {n}", paired(B, END, f, A, C))
    L = shards(f"{TAG}_lead")
    if L:
        for n, f in (("success", fails("success")), ("force (N)", lambda e: e["lead1_N"]), ("own command against it", lambda e: e["lead1_against"])):
            r = ("detour_strong", "L>F>L")  # the last metre is not reached in every episode: scenes that both arms have
            both = set(table(L, r, f, A)[0]) & set(table(L, r, f, P3S)[0])
            show(f"partner leads at the end: {n}{'' if n == 'success' else ', last metre'}, vs P3S", paired([e for e in L if (e["task"], e["i"]) in both], r, f, A, P3S))
