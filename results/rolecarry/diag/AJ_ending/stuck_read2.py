"""Controls for stuck_read.py: rest point on successful episodes' inputs; stuck rate by the way the goal lies when the bar first comes within 1 m; how precisely the actor's hidden layer holds the remaining way."""
import contextlib, io
with contextlib.redirect_stdout(io.StringIO()):
    from stuck_read import *  # noqa: F403
rng = np.random.default_rng(0)
g = np.arange(-1.2, 1.201, .1); G = np.array([(p, q) for p in g for q in g])
def rest(name, x):  # x (1, .): where the command is smallest, as distance from the true goal; and the command if the bar were exactly on the goal
    o = np.repeat(x[:, 6:], len(G), 0); o[:, 26:28] += G / 5
    w = np.linalg.norm(ask(name, o)[:, :2], axis=1); j = w.argmin()
    z = x[:, 6:].copy(); z[:, 26:28] -= x[:, :2] / 5
    return np.linalg.norm(x[0, :2] + G[j]), np.linalg.norm(ask(name, z)[0, :2])
for a in S:
    print(f"\n{a}")
    R = {}
    for nm in ("st", "ok"):
        L = S[a][nm]; L = [L[i] for i in rng.permutation(len(L))[:450]]
        P = []
        for e, x in L:
            d = np.hypot(x[:, 0], x[:, 1]); q = np.flatnonzero((d > .3) & (d < .7))
            if len(q): P.append(rest(e["name"], x[q[-1]:q[-1] + 1]))
        P = np.array(P); R[nm] = P
        print(f"  {'stuck' if nm == 'st' else 'success'} inputs at 0.3-0.7 m (n {len(P)}): rest point to true goal 10/50/90% {np.percentile(P[:, 0], [10, 50, 90]).round(2)}, within 0.25 m {np.mean(P[:, 0] <= .25):.2f} | command with the bar put exactly on the goal, median {np.median(P[:, 1]):.2f}")
    print("  stuck rate by goal direction from the own bar axis when first within 1 m (0 = toward the partner, 180 = behind the learner), episodes that end stuck or successful:")
    B = {}
    for e, x in zip(E, X):
        if e["name"][:3] != a or not len(x): continue
        stuck = e["outcome"] == "timeout" and .25 <= e["d_end"] < 1.5
        if not (stuck or e["outcome"] == "success"): continue
        q = np.flatnonzero(np.hypot(x[:, 0], x[:, 1]) < 1)
        if not len(q): continue
        b = bar(x[q[:1], 6:], x[q[:1], :2])[0]; t = np.degrees(np.arctan2(abs(b[1]), b[0])); B.setdefault(min(int(t // 45), 3), []).append(stuck)
    print("    ", {f"{45 * k}-{45 * k + 45}": f"{np.mean(v):.2f} (n {len(v)})" for k, v in sorted(B.items())})
    err = {"input": [], "hidden": []}; er2 = {"st": [], "ok": []}
    for s in ("72", "73", "78", "79"):
        n = f"{a}_s{s}"; ask(n, X[0][:1, 6:]) if len(X[0]) else None; ask(n, np.zeros((1, 176)))
        I = [i for i, (e, x) in enumerate(zip(E, X)) if e["name"] == n and len(x)]
        tr = [i for i in I if E[i]["i"] % 2 == 0]; te = [i for i in I if E[i]["i"] % 2]
        cut = lambda J: np.concatenate([X[i][::4] for i in J])  # noqa: E731
        xt, xe = cut(tr), cut(te)
        def feats(x, k):
            o = x[:, 6:]
            if k == "hidden":
                with torch.no_grad(): o = A[n].mu[:-1](torch.as_tensor(o)).numpy()
            return np.c_[o, np.ones(len(o))].astype(float)
        yt, ye = bar(xt[:, 6:], xt[:, :2]), bar(xe[:, 6:], xe[:, :2])
        for k in err:
            F = feats(xt, k); W = np.linalg.solve(F.T @ F + 1e-3 * np.eye(F.shape[1]), F.T @ yt)
            r = feats(xe, k) @ W - ye; err[k].append(np.sqrt((r ** 2).sum(1).mean()))
    print("  remaining way (vector in the bar frame) read off by a linear map, held-out scenes, RMS error (m), by seed:", {k: np.round(v, 3) for k, v in err.items()}, "| spread of the way itself", np.sqrt((ye - ye.mean(0)).var(0).sum()).round(2))
