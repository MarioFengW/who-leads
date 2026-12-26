"""Read the F>L>F traces: outcome per variant, what a timeout looks like, remaining way at the switch."""
import collections, json
from pathlib import Path
import numpy as np

H = Path(__file__).resolve().parent
E = [e for k in range(3) for e in json.loads((H / f"p3s_{k}.json").read_text())]
key = lambda e: (e["name"], e["task"], e["i"], e["seat"])  # noqa: E731
old = {key(e): e for e in (json.loads(x) for x in open(H.parent / "V4_eval/cand_v3.jsonl")) if e["row"] == "F>L>F"}
G = {(e["variant"], *key(e)): e for e in E}
own = [e for e in E if e["variant"] == "own"]
print("own reproduces the record:", sum(e["outcome"] == old[key(e)]["outcome"] and abs(e["time"] - old[key(e)]["time"]) < 1e-9 for e in own), "of", len(own))
C = [key(e) for e in own if e["t_sw2"]]
print("episodes reaching phase C:", len(C), "same switch time in all variants:", all(abs(G[v, *k]["t_sw2"] - G["own", *k]["t_sw2"]) < 1e-9 for v in ("geo", "fresh", "long") for k in C))
rng = np.random.default_rng(0)
sc = sorted({k[1:3] for k in C}); sd = sorted({k[0] for k in C})
def ci(f):  # f: key -> value; bootstrap over scenes and seeds
    M = collections.defaultdict(list)
    for k in C: M[k[0], k[1:3]].append(f(k))
    B = []
    for _ in range(2000):
        x = [v for s in rng.choice(4, 4) for c in rng.choice(len(sc), len(sc)) for v in M.get((sd[s], sc[c]), [])]
        B.append(np.mean(x))
    return f"{np.mean([f(k) for k in C]):+.3f} [{np.percentile(B, 2.5):+.3f}, {np.percentile(B, 97.5):+.3f}]"
for v in ("own", "geo", "fresh", "long"):
    o = [G[v, *k]["outcome"] for k in C]
    print(f"  from the switch on, {v:6s}", " ".join(f"{q} {o.count(q) / len(o):.3f}" for q in ("success", "timeout", "collision", "detach")), "| success minus own", ci(lambda k: float(G[v, *k]["outcome"] == "success") - float(G["own", *k]["outcome"] == "success")))
L = lambda e: np.array([r for r in e["log"] if r[1] == 2] or [e["log"][-1]])  # noqa: E731
print("AT THE SWITCH, by final outcome (own)")
for q in ("success", "timeout", "collision"):
    Y = [G["own", *k] for k in C if G["own", *k]["outcome"] == q]
    Z = [L(e) for e in Y]; Z = [z for z in Z if len(z)]
    print(f"  {q:9s} n {len(Y)} time left {45 - np.median([e['t_sw2'] for e in Y]):.1f} s | way left {np.median([z[0, 4] for z in Z]):.2f} m | clearance {np.median([z[0, 6] for z in Z]):.2f} | role head {np.mean([z[0, 14] for z in Z]):.2f}")
print("TIMEOUTS (own): the last 5 s")
Y = [G["own", *k] for k in C if G["own", *k]["outcome"] == "timeout"]
W = np.array([L(e)[-25:].mean(0) for e in Y])
print("  way left: quartiles", np.percentile(W[:, 4], [10, 25, 50, 75, 90]).round(2), "| clearance", np.percentile(W[:, 6], [10, 50, 90]).round(2), "| speed", np.percentile(W[:, 8], [10, 50, 90]).round(3), "| own command toward the route", np.percentile(W[:, 9], [10, 50, 90]).round(2), "size", np.percentile(W[:, 10], [10, 50, 90]).round(2), "| role head", W[:, 14].mean().round(2))
print("PROGRESS of phase C: median over episodes of route progress speed (m/s) and own command toward the route, by seconds after the switch")
for q in ("success", "timeout", "collision"):
    Z = [L(G["own", *k]) for k in C if G["own", *k]["outcome"] == q]
    print(f"  {q:9s}", "  ".join(f"{a}-{b}s: {np.median(x[:, 0]):+.2f}/{np.median(x[:, 1]):+.2f}/{np.median(x[:, 2]):.2f}" for a, b in ((0, 1), (1, 2), (2, 4), (4, 8), (8, 12), (12, 16), (16, 24)) for x in [np.array([z[(z[:, 0] - z[0, 0] >= a) & (z[:, 0] - z[0, 0] < b)][:, [7, 9, 10]].mean(0) for z in Z if z[-1, 0] - z[0, 0] >= b])] if x.ndim == 2 and len(x) > 4), " (speed/own along/own size)")
f = lambda z: (z[0, 4] - z[:, 4].min(), z[-1, 4])  # noqa: E731
print("TIMEOUTS: way gained after the switch, way left at the end")
P = np.array([f(L(e)) for e in Y]); print("  gained", np.percentile(P[:, 0], [10, 25, 50, 75, 90]).round(2), "left", np.percentile(P[:, 1], [10, 25, 50, 75, 90]).round(2))
stall = [np.mean(L(e)[:, 8] < 0.05) for e in Y]; print("  share of phase C with the bar slower than 0.05 m/s:", np.percentile(stall, [10, 25, 50, 75, 90]).round(2))
Z = [L(G["own", *k]) for k in C if G["own", *k]["outcome"] == "success"]; print("  same in successes:", np.percentile([np.mean(z[:, 8] < 0.05) for z in Z], [10, 50, 90]).round(2))
print("long, what became of the 45 s timeouts:", collections.Counter(G["long", *k]["outcome"] for k in C if G["own", *k]["outcome"] == "timeout"))
print("geo, what became of the timeouts:", collections.Counter(G["geo", *k]["outcome"] for k in C if G["own", *k]["outcome"] == "timeout"), "collisions:", collections.Counter(G["geo", *k]["outcome"] for k in C if G["own", *k]["outcome"] == "collision"))
print("\nFINAL APPROACH in phase C: median speed (m/s) / speed toward goal / own command size, and seconds spent per episode, by distance to the goal")
goal = {}
for v in ("own", "geo"):
    for q in ("success", "timeout"):
        X = [L(G[v, *k]) for k in C if G[v, *k]["outcome"] == q]
        if not X: continue
        A = np.concatenate(X)
        print(f"  {v:4s} {q:8s} n {len(X):3d}", "  ".join(f"{a}-{b}m: {np.median(m[:, 8]):.2f}/{np.median(m[:, 7]):+.2f}/{np.median(m[:, 10]):.2f} {len(m) * 0.2 / len(X):.1f}s" for a, b in ((0, .25), (.25, .5), (.5, 1), (1, 1.5), (1.5, 2.5), (2.5, 4)) for m in [A[(A[:, 5] >= a) & (A[:, 5] < b)]] if len(m) > 5))
print("seconds from the first time within 1.5 m of the goal to the end:")
for v in ("own", "geo", "long"):
    t = [z[-1, 0] - z[z[:, 5] < 1.5][0, 0] for k in C if G[v, *k]["outcome"] == "success" for z in [L(G[v, *k])] if (z[:, 5] < 1.5).any()]
    print(f"  {v:4s} successes n {len(t)}", np.percentile(t, [10, 25, 50, 75, 90]).round(1))
t = [(e["t_sw2"], next((r[0] for r in e["log"] if r[1] == 2 and r[5] < 1.5), None)) for e in Y]
print("timeouts (own): got within 1.5 m", np.mean([b is not None for a, b in t]).round(2), "of them, time still left then: quartiles", np.percentile([45 - b for a, b in t if b], [10, 25, 50, 75, 90]).round(1))
print("timeouts: closest distance to the goal, quartiles", np.percentile([L(e)[:, 5].min() for e in Y], [10, 25, 50, 75, 90]).round(2), "| ever within 0.25 m", np.mean([L(e)[:, 5].min() < .25 for e in Y]).round(2))
kind = collections.Counter()
for e in Y:
    z = L(e); w = z[-25:].mean(0)
    kind["within 1.5 m of the goal, crawling" if w[5] < 1.5 and w[8] < .15 else "within 1.5 m, moving" if w[5] < 1.5 else "farther, bar slower than 0.05 m/s" if w[8] < .05 else "farther, still moving"] += 1
print("timeouts, last 5 s:", dict(kind))
