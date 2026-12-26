"""How a stuck ending comes about: the way the goal lies at 1 m, at the closest point and at the end; and the command by that direction at the same distance (all episodes)."""
import contextlib, io
with contextlib.redirect_stdout(io.StringIO()):
    from stuck_read import *  # noqa: F403
rng = np.random.default_rng(0)
an = lambda x: np.degrees(np.arctan2(np.abs(bar(x[:, 6:], x[:, :2])[:, 1]), bar(x[:, 6:], x[:, :2])[:, 0]))  # noqa: E731
for a in S:
    n = {True: 0, False: 0}; end = []; cm = []
    for e, x in zip(E, X):
        if e["name"][:3] != a or not len(x): continue
        d = np.hypot(x[:, 0], x[:, 1]); t = an(x); q = np.flatnonzero(d < 1)
        stuck = e["outcome"] == "timeout" and .25 <= e["d_end"] < 1.5
        if stuck and len(q): n[bool(t[q[0]] >= 135)] += 1; end.append((t[q[0]] >= 135, t[-1], d.min(), d[-1]))
        z = (d > .3) & (d < .7)
        if z.any():
            c = along(e["name"], x[z][:, 6:], x[z][:, :2])
            for k in range(4):
                w = (np.minimum(t[z] // 45, 3) == k)
                if w.any(): cm.append((k, c[w].mean(), (e["row"], e["task"], e["i"]), stuck))
    end = np.array(end, float); b = end[:, 0] == 1
    print(f"{a}: stuck episodes that came within 1 m: goal behind the learner at first {n[True]}, elsewhere {n[False]}")
    print(f"   of those that started behind: at the end behind {np.mean(end[b, 1] >= 135):.2f}, sideways {np.mean((end[b, 1] >= 45) & (end[b, 1] < 135)):.2f}, toward the partner {np.mean(end[b, 1] < 45):.2f}; closest distance 10/50/90% {np.percentile(end[b, 2], [10, 50, 90]).round(2)}, final {np.percentile(end[b, 3], [10, 50, 90]).round(2)}; closest under 0.25 m {np.mean(end[b, 2] < .25):.2f}")
    for k in range(4):
        v = [(c, s) for q, c, s, _ in cm if q == k]; m = {}
        for c, s in v: m.setdefault(s, []).append(c)
        u = np.array([np.mean(y) for y in m.values()]); bs = [u[rng.integers(0, len(u), len(u))].mean() for _ in range(3000)]
        print(f"   command toward the goal at 0.3-0.7 m, goal at {45 * k}-{45 * k + 45} deg: {u.mean():+.3f} [{np.percentile(bs, 2.5):+.3f}, {np.percentile(bs, 97.5):+.3f}] ({len(v)} episodes, {len(u)} scenes)")
