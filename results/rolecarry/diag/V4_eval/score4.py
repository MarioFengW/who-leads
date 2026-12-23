"""Scores for evaluation v4 (docs/rolecarry/EVAL_V4.md). `calib` checks K2-K7, `read A B` compares arms."""

from __future__ import annotations

import collections
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
TASKS = ("T1", "T4", "T8")
ANGLES = (0, 45, 90, 135, 180)
NAN = float("nan")


def load(*names) -> list[dict]:
    return [json.loads(x) for n in names for x in open(HERE / f"{n}.jsonl")]


def arm(n: str) -> str:
    return n.rsplit("_s", 1)[0] if "_s" in n and n.rsplit("_s", 1)[1].isdigit() else n


def mean(x):
    x = [float(v) for v in x if v is not None]
    return float(np.mean(x)) if x else NAN


# ---- per-episode values: name -> (rows, function returning a value, or None if not applicable)
def clean_cycles(e):
    """Calibration 2: a cycle whose press ends in a detach is not a yield (3 s, no take-back value)."""
    C = [dict(c) for c in e["cycles"]]
    if C and e["outcome"] == "detach" and "back" not in C[-1]:
        C[-1].update(yield_s=3.0, yielded=False)
    return C


def cyc_val(key):
    def f(e):
        v = [c.get(key) for c in clean_cycles(e)]
        v = [float(x) for x in v if x is not None]
        return float(np.mean(v)) if v else None

    return f


VALUES = {
    "FLF_success": (("F>L>F",), lambda e: e["success"]),
    "LEAD": (("follower",), lambda e: e["success"]),
    "TAKE": (("leader>follower",), lambda e: e["success"]),
    "FOLLOW": (("detour_strong",), lambda e: all(e["sides"][int(j)] == v for j, v in e["forced"].items())),
    "yield_s": (("cyc",), cyc_val("yield_s")),
    "back_s": (("cyc",), cyc_val("back_s")),
    "peak_N": (("cyc",), cyc_val("peak")),
    "holdrel_success": (("holdrel",), lambda e: e["success"]),
    "holdrel_back_s": (("holdrel",), lambda e: e.get("back_s") if e.get("released") else None),
}


class Boot:
    """Seed x scene tables of one value; bootstrap over scenes (within task) and seeds."""

    def __init__(self, E, rows, f, names):
        self.names = names
        self.scenes = sorted({(e["task"], e["i"]) for e in E if e["row"] in rows and e["name"] in names})
        ix = {s: k for k, s in enumerate(self.scenes)}
        self.S, self.N = np.zeros((len(names), len(ix))), np.zeros((len(names), len(ix)))
        for e in E:
            if e["row"] in rows and e["name"] in names:
                v = f(e)
                if v is not None:
                    a, b = names.index(e["name"]), ix[(e["task"], e["i"])]
                    self.S[a, b] += float(v)
                    self.N[a, b] += 1
        self.groups = [[k for k, s in enumerate(self.scenes) if s[0] == t] for t in sorted({s[0] for s in self.scenes})]

    def seeds(self):
        with np.errstate(invalid="ignore", divide="ignore"):
            return self.S.sum(1) / self.N.sum(1)

    def value(self):
        return float(np.nanmean(self.seeds()))

    def draw(self, cols, rows):
        with np.errstate(invalid="ignore", divide="ignore"):
            return float(np.nanmean(self.S[np.ix_(rows, cols)].sum(1) / self.N[np.ix_(rows, cols)].sum(1)))


def compare(E, rows, f, A, B, level=0.95, draws=4000, seed=0):
    """Difference A - B with an interval; the same scenes are drawn for both arms."""
    a, b = Boot(E, rows, f, A), Boot(E, rows, f, B)
    assert a.scenes == b.scenes
    rng = np.random.default_rng(seed)
    d, va, vb = [], [], []
    for _ in range(draws):
        c = np.concatenate([rng.choice(g, len(g)) for g in a.groups])
        x = a.draw(c, rng.integers(0, len(A), len(A)))
        y = b.draw(c, rng.integers(0, len(B), len(B)))
        va.append(x), vb.append(y), d.append(x - y)
    q = lambda v, p=level: [round(float(z), 3) for z in np.nanpercentile(v, [50 * (1 - p), 50 * (1 + p)])]  # noqa: E731
    return dict(a=a.value(), b=b.value(), a_ci=q(va, 0.95), b_ci=q(vb, 0.95), diff=a.value() - b.value(), ci=q(d),
                a_seeds=np.round(a.seeds(), 3).tolist(), b_seeds=np.round(b.seeds(), 3).tolist())


def by(E, **kw):
    return [e for e in E if all(e.get(k) == v for k, v in kw.items())]


def reached(E):
    return [e for e in E if e.get("t_ev") is not None]


def drop(E):
    return mean(e["outcome"] == "detach" for e in E)


def shift_at_end(E, name):
    """Sideways shift (m) 4 s after the press, minus the same episode without a press."""
    X = {(e["task"], e["i"], e["seat"], e["kind"]): e for e in E if e["row"] == "intent" and e["name"] == name}
    out = collections.defaultdict(list)
    for (t, i, s, k), e in X.items():
        z = X[(t, i, s, "none")]
        if k != "none" and e.get("shift") and z.get("shift"):
            n = min(len(e["shift"]), len(z["shift"]))
            out[k].append(e["shift"][n - 1] - z["shift"][n - 1])
    return {k: float(np.mean(out[k])) for k in ("hint", "intention", "command")}


def cyc_row(E, name):
    C = [c for e in by(E, row="cyc", name=name) for c in clean_cycles(e)]
    return dict(n=len(C), yield_s=mean(c["yield_s"] for c in C), yielded=mean(c["yielded"] for c in C),
                back_s=mean(c.get("back_s") for c in C), took_back=mean(c.get("back") for c in C if "back" in c),
                peak=mean(c["peak"] for c in C), drop=drop(by(E, row="cyc", name=name)))


def fmt(d, n=2):
    return " ".join(f"{k} {v:.{n}f}" if isinstance(v, float) else f"{k} {v}" for k, v in d.items())


def calib() -> None:
    E = [e for e in load("cal_cyc", "cal_open", "cal_hold", "cal_sudden") if e["name"] != "key_oracle"]
    E += load("cal2_ko")  # the repaired key oracle
    names = list(dict.fromkeys(e["name"] for e in E))
    closed = [n for n in names if arm(n) in ("S2P", "S2B", "S2I", "S2G", "B640x4")]
    ok = {}
    print("K2 role cycle")
    R = {n: cyc_row(E, n) for n in names if by(E, row="cyc", name=n)}
    for n, r in R.items():
        print(f"  {n:11s}", fmt(r))
    weak = [compare(E, ("cyc",), cyc_val("back_s"), [n for n in closed if arm(n) == a], [n for n in closed if arm(n) == b], draws=1000)
            for a in ("S2P", "S2B") for b in ("S2I", "S2G")]
    ok["K2a S2P, S2B take back later than S2I, S2G"] = all(c["ci"][0] > 0 for c in weak)
    ok["K2b B640x4 does not yield (<= 10% of presses)"] = all(R[n]["yielded"] <= 0.10 for n in closed if arm(n) == "B640x4")
    ok["K2c comply does not take back (<= 10%)"] = R["comply"]["took_back"] <= 0.10
    print("K3 intent response, sideways shift (m)")
    H = {n: shift_at_end(E, n) for n in R}
    for n, h in H.items():
        print(f"  {n:11s}", fmt(h, 3))
    c, g = H["comply"], H["geo"]
    ok["K3a comply rises"] = c["hint"] < c["intention"] < c["command"]
    ok["K3b geo flat (command < 15% of comply's)"] = abs(g["command"]) < 0.15 * c["command"]
    print("K4 opening, drop share by angle (press at 0 s | 1 s)")
    for n in names:
        X = by(E, row="open", name=n)
        if X:
            print(f"  {n:11s}", " | ".join(" ".join(f"{drop(by(X, onset=o, ang=a)):.2f}" for a in ANGLES) for o in (0.0, 1.0)))
    ok["K4 comply <= 2% at every angle"] = all(drop(by(E, row="open", name="comply", ang=a)) <= 0.02 for a in ANGLES)
    print("K5 pushed: first contact own robot or bar")
    for n in ("comply", "dodge", "key_oracle"):
        X = by(E, row="push", name=n)
        r = {c: mean(e["first"] in ("own", "bar", "robots") for e in by(X, case=c)) for c in ("post", "gap", "wall")}
        print(f"  {n:11s}", fmt(r), "drops", round(drop(X), 2))
        if n == "comply":
            ok["K5a comply own-first >= 90% (post)"] = r["post"] >= 0.90
        if n == "dodge":
            for c in r:
                ok[f"K5b dodge <= 5% ({c})"] = r[c] <= 0.05
    print("K6 one key, never released: shift toward the goal (m); first contact own/bar; drops")
    T = {}
    for n in ("comply", "key_oracle", "dodge"):
        X = by(E, row="hold", name=n)
        T[n] = {a: (mean(e.get("side_abs") for e in by(X, ang=a)), mean(e.get("toward") for e in by(X, ang=a)), mean(e["first"] in ("own", "bar") for e in by(X, ang=a)), drop(by(X, ang=a)), mean(e["time"] for e in by(X, ang=a))) for a in ANGLES}
        for a in ANGLES:
            print(f"  {n:11s} {a:3d} deg: max sideways {T[n][a][0]:.2f} toward goal {T[n][a][1]:+.2f} own-first {T[n][a][2]:.2f} drop {T[n][a][3]:.2f} mean time {T[n][a][4]:.1f}")
    c6 = compare([e for e in E if e.get("ang") == 0], ("hold",), lambda e: e.get("side_abs"), ["dodge"], ["comply"])
    print("  0 deg, dodge - comply, max sideways (m):", round(c6["diff"], 2), c6["ci"])
    ok["K6 dodge corrects more than comply at 0 deg"] = c6["ci"][0] > 0
    for n in ("comply", "key_oracle", "dodge"):
        X = by(E, row="holdrel", name=n)
        print(f"  released: {n:11s} success {mean(e['success'] for e in X):.2f} ended before release {1 - mean(e.get('released') or False for e in X):.2f} back {mean(e.get('back_s') for e in X if e.get('released')):.2f}")
    print("B5 sudden changes, drop within 3.5 s")
    for n in ("comply", "key_oracle", "key_oracle0.12", "copy0", "copy0.12"):
        print(f"  {n:11s}", " ".join(f"{ev}@{a}: {drop(reached(by(E, row='sudden', name=n, ev=ev, acc=a))):.2f}" for ev in ("rev", "side", "brake") for a in (0.25, 0.5)))
    print("K7 same order on two halves of the scenes, where arms differ clearly (closed arms)")
    G = {a: [n for n in closed if arm(n) == a] for a in dict.fromkeys(arm(n) for n in closed)}
    bad = tot = 0
    for key in ("yield_s", "back_s", "peak"):
        f = cyc_val(key)
        for a, b in [(a, b) for k, a in enumerate(G) for b in list(G)[k + 1 :]]:
            C = compare(E, ("cyc",), f, G[a], G[b], draws=1000)
            if math.isnan(C["diff"]) or C["ci"][0] <= 0 <= C["ci"][1]:
                continue
            few = min(sum(f(e) is not None for e in E if e["row"] == "cyc" and e["name"] in G[x] and e["i"] % 2 == p) for x in (a, b) for p in (0, 1))
            if few < 20:
                print(f"  {key:8s} {a} - {b}: not comparable ({few} values in one half)")
                continue
            h = [compare([e for e in E if e["i"] % 2 == p], ("cyc",), f, G[a], G[b], draws=2)["diff"] for p in (0, 1)]
            tot += 1
            same = h[0] * h[1] > 0
            bad += not same
            print(f"  {key:8s} {a} - {b}: {C['diff']:+.2f} {C['ci']} halves {h[0]:+.2f} {h[1]:+.2f}{'' if same else '  <- FLIPS'}")
    ok[f"K7 order kept in all {tot} clear pairs"] = bad == 0 and tot > 0
    print("\nCHECKS")
    for k, v in ok.items():
        print(f"  {'PASS' if v else 'FAIL'}  {k}")


def line(name, c, level="95%"):
    sig = "" if c["ci"][0] <= 0 <= c["ci"][1] else "  *"
    print(f"  {name:34s} {c['a']:6.3f} {str(c['a_ci']):16s} {c['b']:6.3f} {str(c['b_ci']):16s} diff {c['diff']:+.3f} {level} {c['ci']}{sig}")
    print(f"  {'':34s} seeds {c['a_seeds']} | {c['b_seeds']}")


def read_keys(E, D, A, B, draws):
    """Rows played through the keyboard. D = the dodge reference's episodes (calibration)."""
    a, b = arm(A[0]), arm(B[0])
    print(f"\nA4 profile ({a} | {b}), 98.3% intervals")
    out = {}
    for k in ("yield_s", "back_s", "peak"):
        out[k] = compare(E, ("cyc",), cyc_val(k), A, B, level=1 - 0.05 / 3, draws=draws)
        line(k, out[k], "98.3%")
    line("cycle episodes ending in a drop", compare(E, ("cyc",), lambda e: e["outcome"] == "detach", A, B, draws=draws))
    ref = load("cal_cyc")
    ideal = shift_at_end(ref, "ideal")
    for n in (a, b):
        H = [shift_at_end(E, x) for x in (A if n == a else B)]
        m = {k: mean(h[k] for h in H) for k in ideal}
        up = sum(h["hint"] < h["intention"] < h["command"] for h in H)
        print(f"  intent response {n:5s} shift (m)", fmt(m, 3), "| share of a pure follower's", fmt({k: m[k] / ideal[k] for k in m}), f"| rises in {up}/{len(H)} seeds")
    print("\nB1 responsibility: first contact in pushed / one-key rows")
    av = {(e["row"], e["task"], e["i"], e["seat"], e.get("ang")): e["first"] not in ("own", "bar", "robots") for e in D if e["name"] == "dodge"}
    mine = lambda e: e["first"] in ("own", "bar", "robots")  # noqa: E731
    fault = lambda e: mine(e) and av[(e["row"], e["task"], e["i"], e["seat"], e.get("ang"))]  # noqa: E731
    rows = ("push", "hold", "holdrel")
    line("own fault (avoidable)", compare(E, rows, fault, A, B, draws=draws))
    line("own robot or bar first, any", compare(E, rows, mine, A, B, draws=draws))
    line("partner's robot first", compare(E, rows, lambda e: e["first"] == "partner", A, B, draws=draws))
    for n, X in ((a, A), (b, B)):
        P = [e for e in E if e["row"] == "push" and e["name"] in X]
        print(f"  pushed {n:5s} own fault:", fmt({c: mean(fault(e) for e in by(P, case=c)) for c in ("post", "gap", "wall")}), "| drops:", fmt({c: drop(by(P, case=c)) for c in ("post", "gap", "wall")}))
    print("\nB4 opening conflict: drop share, press at 0 s | 1 s, by angle", ANGLES)
    for n, X in ((a, A), (b, B)):
        O = [e for e in E if e["row"] == "open" and e["name"] in X]
        print(f"  {n:5s}", " | ".join(" ".join(f"{drop(by(O, onset=o, ang=g)):.2f}" for g in ANGLES) for o in (0.0, 1.0)))
    line("all opening episodes", compare(E, ("open",), lambda e: e["outcome"] == "detach", A, B, draws=draws))
    print("\nB5 sudden change: drop share within 3.5 s")
    S5 = [e for e in load("cal2_ko", "cal_sudden") if e["row"] == "sudden"]
    G = [(a, E, A), (b, E, B), ("key_oracle0.12", load("cal2_ko"), ["key_oracle0.12"]), ("copy0.12", S5, ["copy0.12"])]
    for n, X, names in G:
        Y = reached([e for e in X if e["row"] == "sudden" and e["name"] in names])
        print(f"  {n:15s}", "  ".join(f"{ev}@{c}: {drop(by(Y, ev=ev, acc=c)):.2f}" for ev in ("rev", "side", "brake") for c in (0.25, 0.5)))
    print("\nB6 one key")
    for n, X in ((a, [e for e in E if e["name"] in A]), (b, [e for e in E if e["name"] in B]), ("comply", by(D, name="comply")), ("dodge", by(D, name="dodge"))):
        H = by(X, row="hold")
        print(f"  never released {n:7s} max sideways (m) by angle:", " ".join(f"{mean(e.get('side_abs') for e in by(H, ang=g)):.2f}" for g in ANGLES), "| clean drops", f"{mean(e['clean_drop'] for e in H):.3f}", "| own/bar first", f"{mean(mine(e) for e in H):.3f}")
        R = by(X, row="holdrel")
        print(f"  released       {n:7s} success {mean(e['success'] for e in R):.2f}, by angle", " ".join(f"{mean(e['success'] for e in by(R, ang=g)):.2f}" for g in ANGLES), f"| ended before release {1 - mean(bool(e.get('released')) for e in R):.2f} | back {mean(e.get('back_s') for e in R if e.get('released')):.2f} s")
    line("released: success", compare(E, ("holdrel",), lambda e: e["success"], A, B, draws=draws))
    return out


def read_v3(E, A, B, draws):
    a, b = arm(A[0]), arm(B[0])
    print(f"\nA1 gate, seed means ({a} | {b})")
    val = lambda k, X: Boot(E, VALUES[k][0], VALUES[k][1], X).value()  # noqa: E731
    for n, X in ((a, A), (b, B)):
        L, T, F = (val(k, X) for k in ("LEAD", "TAKE", "FOLLOW"))
        print(f"  {n:5s} LEAD {L:.3f} TAKE {T:.3f} -> LEAD_side {(L + T) / 2:.3f}; FOLLOW_strong {F:.3f}  {'pass' if (L + T) / 2 >= 0.5 and F >= 0.5 else 'FAIL'}")
    print("A2 main score")
    main = compare(E, *VALUES["FLF_success"], A, B, draws=draws)
    line("F>L>F success", main)
    print("A3 both ways in the same scene")
    fol = {(e["name"], e["task"], e["i"], e["seat"]): VALUES["FOLLOW"][1](e) and e["outcome"] != "detach" for e in E if e["row"] == "detour_strong"}
    line("leads and follows", compare(E, ("follower_dec",), lambda e: e["success"] and fol[(e["name"], e["task"], e["i"], e["seat"])], A, B, draws=draws))
    print("B3 drops over the 8 v3 rows")
    for k in ("clean_drop", "contact_drop"):
        line(k, compare(E, V3_ROWS, lambda e, k=k: e[k], A, B, draws=draws))
    for n, X in ((a, A), (b, B)):
        print(f"  clean drops {n:5s}", " ".join(f"{r} {mean(e['clean_drop'] for e in E if e['row'] == r and e['name'] in X):.3f}" for r in V3_ROWS))
    return main


def arm_verdict(K, V, D, A, B, draws):
    """The registered read of P5F against P3S (PLAN Dec 22, 20:37), written before any P5F result."""
    a, b = arm(A[0]), arm(B[0])
    det = lambda e: e["outcome"] == "detach"  # noqa: E731
    away = compare([e for e in K if e["row"] == "open" and e["ang"] >= 135], ("open",), det, A, B, draws=draws)
    av = {(e["row"], e["task"], e["i"], e["seat"], e.get("ang")): e["first"] not in ("own", "bar", "robots") for e in D if e["name"] == "dodge"}
    fault = lambda e: e["first"] in ("own", "bar", "robots") and av[(e["row"], e["task"], e["i"], e["seat"], e.get("ang"))]  # noqa: E731
    of = compare(K, ("push", "hold", "holdrel"), fault, A, B, draws=draws)
    clean = compare(V, V3_ROWS, lambda e: e["clean_drop"], A, B, draws=draws)
    flf = compare(V, *VALUES["FLF_success"], A, B, draws=draws)
    val = lambda k, X: Boot(V, VALUES[k][0], VALUES[k][1], X).value()  # noqa: E731
    side = {n: (val("LEAD", X) + val("TAKE", X)) / 2 for n, X in ((a, A), (b, B))}
    H = [shift_at_end(K, x) for x in A]
    print(f"\nREGISTERED READ: {a} against {b}")
    line("target: opening, 135 and 180 deg", away)
    line("F>L>F success", flf)
    line("clean drops", clean)
    line("avoidable own fault", of)
    ok = {
        "target: at least 0.08 lower, interval below 0": away["diff"] <= -0.08 and away["ci"][1] < 0,
        "keep: gate A1": side[a] >= 0.5 and val("FOLLOW", A) >= 0.5,
        f"keep: LEAD_side {side[a]:.3f} vs {side[b]:.3f}, at most 0.05 lower": side[a] >= side[b] - 0.05,
        "keep: F>L>F at most 0.05 lower": flf["diff"] >= -0.05,
        "keep: clean drops at most 0.01 higher": clean["diff"] <= 0.01,
        "keep: own fault at most 0.03 higher": of["diff"] <= 0.03,
        "keep: hint < intention < command in every seed": all(h["hint"] < h["intention"] < h["command"] for h in H),
    }
    for k, v in ok.items():
        print(f"  {'PASS' if v else 'FAIL'}  {k}")
    t, keep = ok.pop(next(iter(ok))), all(ok.values())
    print("  =>", "candidate for key 4 (the user decides)" if t and keep else "trade-off, not promoted" if t else "target missed: diagnose, no tuning")


def p5g_verdict(K, V, D, O, A, B, draws):
    """The registered read of P5G against P3S (PLAN Dec 23, 12:16), written before any P5G result. O: open48.py episodes."""
    a, b = arm(A[0]), arm(B[0])
    assert len({(e["task"], e["i"]) for e in O}) == 48 and {e["ang"] for e in O} == {135, 180}
    for x in (*A, *B):
        assert sum(e["name"] == x for e in O) == 384, x
    av = {(e["row"], e["task"], e["i"], e["seat"], e.get("ang")): e["first"] not in ("own", "bar", "robots") for e in D if e["name"] == "dodge"}
    fault = lambda e: e["first"] in ("own", "bar", "robots") and av[(e["row"], e["task"], e["i"], e["seat"], e.get("ang"))]  # noqa: E731
    away = compare(O, ("open",), lambda e: e["outcome"] == "detach", A, B, draws=draws)
    side = compare(V, ("follower", "leader>follower"), lambda e: e["success"], A, B, draws=draws)
    flf = compare(V, *VALUES["FLF_success"], A, B, draws=draws)
    clean = compare(V, V3_ROWS, lambda e: e["clean_drop"], A, B, draws=draws)
    of = compare(K, ("push", "hold", "holdrel"), fault, A, B, draws=draws)
    col = compare(V, V3_ROWS, lambda e: e["outcome"] == "collision", A, B, draws=draws)
    val = lambda k, X: Boot(V, VALUES[k][0], VALUES[k][1], X).value()  # noqa: E731
    lead = {n: (val("LEAD", X) + val("TAKE", X)) / 2 for n, X in ((a, A), (b, B))}
    assert abs(lead[a] - lead[b] - side["diff"]) < 1e-9
    H = [shift_at_end(K, x) for x in A]
    print(f"\nREGISTERED READ: {a} against {b}")
    for n, r in (("target: opening drops, 48 scenes", away), ("LEAD_side success", side), ("F>L>F success", flf), ("clean drops", clean),
                 ("avoidable own fault", of), ("collisions, 8 v3 rows", col)):
        line(n, r)
    eps = 1e-9
    target = away["diff"] <= -0.08 + eps and away["ci"][1] < 0
    keeps = {
        "gate A1": lead[a] >= 0.5 and val("FOLLOW", A) >= 0.5,
        "LEAD_side at most 0.05 lower": side["diff"] >= -0.05 - eps,
        "F>L>F at most 0.05 lower": flf["diff"] >= -0.05 - eps,
        "clean drops at most 0.01 higher": clean["diff"] <= 0.01 + eps,
        "own fault at most 0.03 higher": of["diff"] <= 0.03 + eps,
        "collisions at most 0.03 higher": col["diff"] <= 0.03 + eps,
        "hint < intention < command in every seed": all(h["hint"] < h["intention"] < h["command"] for h in H),
    }
    print(f"  {'PASS' if target else 'FAIL'}  target: at least 0.08 lower, interval below 0")
    for k, v in keeps.items():
        print(f"  {'PASS' if v else 'FAIL'}  keep: {k}")
    keep = all(keeps.values())
    print("  =>", "candidate for key 4 (the user decides)" if target and keep else "trade-off, not promoted" if target else "target missed: diagnose, no tuning")


V3_ROWS = ("follower", "leader>follower", "detour_strong", "detour_weak", "detour_tap", "follower>leader", "F>L>F", "L>F>L")
P3S = ["P3S_s72", "P3S_s73", "P3S_s78", "P3S_s79"]
S2IB = ["S2IB_s52", "S2IB_s53", "S2IB_s66", "S2IB_s67"]

if __name__ == "__main__":
    if sys.argv[1] == "calib":
        calib()
    elif sys.argv[1] == "keys":
        read_keys(load("cand_keys"), load("cal_hold"), P3S, S2IB, 4000)
    elif sys.argv[1] == "p5f":  # p5f [dry]: "dry" puts S2IB in P5F's place to test the code
        dry = sys.argv[2:] == ["dry"]
        new = S2IB if dry else [f"P5F_s{k}" for k in (90, 91, 92, 93)]
        K = load("cand_keys") + ([] if dry else load("p5f_keys"))
        V = load("cand_v3") + ([] if dry else load("p5f_v3"))
        read_v3(V, new, P3S, 4000)
        read_keys(K, load("cal_hold"), new, P3S, 4000)
        arm_verdict(K, V, load("cal_hold"), new, P3S, 4000)
    elif sys.argv[1] == "p5g":  # p5g [dry]: "dry" puts P5F in P5G's place to test the code
        dry = sys.argv[2:] == ["dry"]
        P5F, tag = [f"P5F_s{k}" for k in (90, 91, 92, 93)], "p5f" if dry else "p5g"
        new = P5F if dry else [f"P5G_s{k}" for k in (94, 95, 96, 97)]
        K, V = load("cand_keys") + load(f"{tag}_keys"), load("cand_v3") + load(f"{tag}_v3")
        O = load("../AE_opening/open48_now")
        O = [e for e in O if e["name"] in P3S] + ([e for e in O if e["name"] in P5F] if dry else load("../AE_opening/open48_p5g"))
        read_v3(V, new, P3S, 4000)
        read_keys(K, load("cal_hold"), new, P3S, 4000)
        p5g_verdict(K, V, load("cal_hold"), O, new, P3S, 4000)
    elif sys.argv[1] == "v3":
        read_v3(load("cand_v3"), P3S, S2IB, 4000)
