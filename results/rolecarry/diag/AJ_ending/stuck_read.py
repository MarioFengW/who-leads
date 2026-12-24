"""Reads stuck_*.npz: is the command small because of the force, the obstacles, the speed, or the goal input? Changes one input at a time and asks the actor again."""
import json, sys
from pathlib import Path
import numpy as np, torch
from who_leads.rolecarry.policy import load_actor
torch.set_num_threads(1)
H = Path(__file__).resolve().parent; RT = H.parents[3]
E, X = [], []
for k in range(2):
    z = np.load(H / f"stuck_{k}.npz"); M = json.loads(str(z["meta"])); c = np.cumsum(z["n"])[:-1]
    E += M; X += np.split(z["x"], c)
rec = {(e["name"], e["row"], e["task"], e["i"], e["seat"]): (e["outcome"], e["time"]) for k in range(4) for e in json.loads((H / f"p5h_end_{k}.json").read_text())}
print("replay equals the registered episodes:", sum(rec[e["name"], e["row"], e["task"], e["i"], e["seat"]] == (e["outcome"], e["time"]) for e in E), "of", len(E))
A = {}
def ask(name, o):
    if name not in A: A[name] = load_actor(RT / f"runs/rolecarry/{name}/final.pt")[0]
    with torch.no_grad(): return A[name].expected_action(torch.as_tensor(o, dtype=torch.float32)).numpy().clip(-1, 1)
def bar(o, d):  # own base frame -> own bar frame
    u = o[:, 8:10] / np.linalg.norm(o[:, 8:10], axis=1, keepdims=True)
    return np.stack((d[:, 0] * u[:, 0] + d[:, 1] * u[:, 1], -d[:, 0] * u[:, 1] + d[:, 1] * u[:, 0]), 1)
def along(name, o, d0):  # command toward the true goal, share of full speed
    b = bar(o, d0); return (ask(name, o)[:, :2] * b).sum(1) / np.linalg.norm(b, axis=1)
S = {"P3S": {}, "P5H": {}}; 
for a in S:
    st, ok = [], []
    for e, x in zip(E, X):
        if e["name"][:3] != a or not len(x): continue
        d = np.hypot(x[:, 0], x[:, 1])
        if e["outcome"] == "timeout" and .25 <= e["d_end"] < 1.5: st.append((e, x[-33:]))  # last 8 s
        elif e["outcome"] == "success":
            q = (d > .3) & (d < .7)
            if q.any(): ok.append((e, x[q]))
    S[a] = dict(st=st, ok=ok); print(f"\n{a}: stuck episodes {len(st)}, successes passing 0.3-0.7 m {len(ok)}")
    def tab(L, f): return np.array([np.mean(f(e, x)) for e, x in L])
    for nm, L in S[a].items():
        c = tab(L, lambda e, x: along(e["name"], x[:, 6:], x[:, :2])); mag = tab(L, lambda e, x: np.linalg.norm(x[:, 3:5], axis=1))
        v = tab(L, lambda e, x: x[:, 2]); ds = tab(L, lambda e, x: np.ptp(np.hypot(x[:, 0], x[:, 1])))
        f = tab(L, lambda e, x: np.linalg.norm(x[:, 6 + 20:6 + 23], axis=1) * 22)
        b = np.concatenate([bar(x[:, 6:], x[:, :2])[-1:] for _, x in L]); ang = np.degrees(np.arctan2(np.abs(b[:, 1]), b[:, 0]))
        print(f"  {nm}: command toward goal {c.mean():+.3f} (10/50/90% {np.percentile(c, [10, 50, 90]).round(3)}), |command| {mag.mean():.3f}, bar speed {v.mean():.3f} m/s, distance range {ds.mean():.3f} m, force {f.mean():.1f} N; goal direction from own bar axis (deg) 0-45 {np.mean(ang < 45):.2f} 45-135 {np.mean((ang >= 45) & (ang < 135)):.2f} 135-180 {np.mean(ang >= 135):.2f}")
    print("  PROBES on the stuck inputs: command toward the true goal")
    def probe(f):
        r = []
        for e, x in S[a]["st"]:
            o = x[:, 6:].copy(); f(o, x[:, :2]); r.append(along(e["name"], o, x[:, :2]).mean())
        r = np.array(r); return f"{r.mean():+.3f}  50% {np.median(r):+.3f}  share above 0.10: {np.mean(r > .1):.2f}"
    un = lambda d: d / np.linalg.norm(d, axis=1, keepdims=True)  # noqa: E731
    def goal(m):
        def f(o, d): o[:, 26:28] += un(d) * m / 5
        return f
    def noforce(o, d): o[:, 20:26] = 0; o[:, 93:160] = 0
    def noobs(o, d): o[:, 29:93] = 0; o[:, 160:] = 1
    def move(o, d): o[:, 14:16] = un(d) * .3 / .5; o[:, 2:4] = un(d) * .3 / .5
    print("   as is                  ", probe(lambda o, d: None))
    print("   no force and memory    ", probe(noforce)); print("   no obstacles seen      ", probe(noobs)); print("   already moving 0.3 m/s ", probe(move))
    for m in (.1, .2, .3, .5, 1.): print(f"   goal {m:.1f} m farther      ", probe(goal(m)))
    print("  WHERE DOES IT THINK THE GOAL IS: shift the goal input over a +-0.8 m grid, everything else as is; bar at rest point = smallest command")
    g = np.arange(-.8, .801, .1); off, rem = [], []
    for e, x in S[a]["st"]:
        x = x[-1:]; o = np.repeat(x[:, 6:], len(g) ** 2, 0); G = np.array([(p, q) for p in g for q in g]); o[:, 26:28] += G / 5
        w = np.linalg.norm(ask(e["name"], o)[:, :2], axis=1); j = w.argmin(); d = x[0, :2]
        off.append(np.linalg.norm(d + G[j])); rem.append((np.linalg.norm(d), np.linalg.norm(G[j]), w[j]))
    rem = np.array(rem); print("   rest point: distance left there (m), 10/50/90%", np.percentile(off, [10, 50, 90]).round(2), "| now left", np.percentile(rem[:, 0], [10, 50, 90]).round(2), "| shift needed", np.percentile(rem[:, 1], [10, 50, 90]).round(2), "| command there", rem[:, 2].mean().round(3))
    print("  STATIC FIELD: command toward the goal by distance, stuck episodes' own inputs with the goal put at that distance in the same direction")
    print("   ", {m: probe(lambda o, d, m=m: o.__setitem__((slice(None), slice(26, 28)), o[:, 26:28] + (un(d) * m - d) / 5)).split()[0] for m in (0., .1, .2, .3, .5, .7, 1., 1.5, 2.)})
