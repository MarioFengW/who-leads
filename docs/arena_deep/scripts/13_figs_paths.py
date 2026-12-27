# Run: ~/agent-workbench/worktrees/who-leads/unified-env/.venv/bin/python ~/agent-workbench/scratch/who-leads/orch/arena_deep/scripts/13_figs_paths.py
"""Path pictures: the scene from above (obstacles grey, start pose of the bar in black with end 0 =
square and end 1 = triangle, goal = dashed circle of 0.25 m) with bar-centre paths coloured by
outcome. The scenes are chosen by rules printed below and written to tables/path_fig_choices.csv,
not by eye:
- P1 (per task): the scene with the bar along the trip at the start (|cos| > 0.7) where A x B
  differs most between "A starts in front" and "B starts in front" (success shares, 16 trips each).
- P2: the same for A x C (A in front against C in front), 1 obstacle.
- P3: B x D time-outs near the goal, the four scenes with the most time-outs for keep_s4 (T1).
- P4: small multiples of typical failures (the commonest kind for each pairing; the scene with the
  most such failures).
- P5: the T1 scenes with the most collisions before 6 s over all trips among A, B and D.
- P6: a T1 scene with one decision where the own-copy pairs of all four A runs pass on one side and
  those of all four B runs on the other (the scene with the most A x B trips passed), by who
  starts in front.
"""
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import lib  # noqa: E402

plt = lib.setup_mpl()
SC = lib.scenes()
T = lib.load_trips()
XY, OFF = lib.load_paths()
BY = lib.class_index(T)
task, out = T["task"].astype(str), T["outcome"].astype(str)
e0, e1, g0, g1 = (T[k].astype(str) for k in ("end0", "end1", "g0", "g1"))
FR = np.load(lib.TAB / "front.npz")
FRONT, COS = FR["front_seat"], FR["cos"]
F = {int(r["trip"]): r for r in lib.read_csv(lib.TAB / "failures.csv")}
SIDES = np.load(lib.TAB / "sides.npz")["sides"]
TN = {"T1": "1 obstacle", "T4": "4 obstacles", "T8": "8 obstacles"}
choices = []


def path(k):
    return XY[OFF[k]:OFF[k + 1]]


def front_group(k):
    return "x" if FRONT[k] < 0 else (g0[k], g1[k])[FRONT[k]]


def bbox(sc, pad=1.2):
    pts = np.array([sc["robot0_start"], sc["robot1_start"], sc["goal"]] + [o["center"] for o in sc["obstacles"] if True])
    core = np.array([sc["robot0_start"], sc["robot1_start"], sc["goal"]])
    x0, x1 = core[:, 0].min() - pad, core[:, 0].max() + pad
    y0, y1 = core[:, 1].min() - 2.2, core[:, 1].max() + 2.2
    return (max(x0, -0.2), min(x1, 14.2), max(y0, -0.2), min(y1, 10.2))


def panel(ax, tk, i, idx, title, zoom=None, mark_front=True, lw=0.8):
    sc = SC[tk][i]
    lib.draw_scene(ax, sc, zoom=zoom or bbox(sc))
    c = Counter(out[idx])
    for k in idx:
        lib.draw_path(ax, path(k), out[k], lw=lw)
    n = len(idx)
    ax.set_title(f"{title}\n{c['success']}/{n} succeed" + (f", {c['collision']} collide" if c["collision"] else "")
                 + (f", {c['detach']} torn loose" if c["detach"] else "") + (f", {c['timeout']} time out" if c["timeout"] else ""), fontsize=8)


# ---- P1: A x B by who starts in front, next to A x A and B x B ---------------------------------------------
for tk in lib.TASKS:
    idx = BY[(tk, "A-B")]
    best, bi = -9, None
    for i in range(64):
        m = idx[T["i"][idx] == i]
        if abs(COS[m[0]]) <= 0.7:
            continue
        fa = np.array([front_group(k) == "A" for k in m])
        d = (out[m[fa]] == "success").mean() - (out[m[~fa]] == "success").mean()
        if d > best:
            best, bi = d, i
    i = bi
    m = idx[T["i"][idx] == i]
    fa = np.array([front_group(k) == "A" for k in m])
    fig, axes = plt.subplots(1, 4, figsize=(15, 4.2))
    aa = BY[(tk, "A-A")]
    bb = BY[(tk, "B-B")]
    panel(axes[0], tk, i, aa[T["i"][aa] == i], "A with A (different runs)")
    panel(axes[1], tk, i, m[fa], "A with B, A starts at the front end")
    panel(axes[2], tk, i, m[~fa], "A with B, B starts at the front end")
    panel(axes[3], tk, i, bb[T["i"][bb] == i], "B with B (different runs)")
    lib.outcome_legend(axes[3], loc="lower right")
    fig.suptitle(f"{TN[tk]}, scene {i}: the same scene and the same robots; only the seat order differs between the two middle panels "
                 f"(front end = the end nearer the goal circle)", y=1.0, fontsize=10)
    fig.tight_layout()
    fig.savefig(lib.FIG / f"P1_{tk}_front_contrast_scene{i}.png")
    plt.close(fig)
    choices.append({"figure": f"P1_{tk}", "task": tk, "scene": i, "rule": "largest success(A in front) - success(B in front) among scenes with |cos|>0.7", "value": round(float(best), 3)})

# ---- P2: A x C, 1 obstacle ------------------------------------------------------------------------------------
tk = "T1"
idx = BY[(tk, "A-C")]
best, bi = -9, None
for i in range(64):
    m = idx[T["i"][idx] == i]
    if abs(COS[m[0]]) <= 0.7:
        continue
    fc = np.array([front_group(k) == "C" for k in m])
    d = (out[m[fc]] == "success").mean() - (out[m[~fc]] == "success").mean()
    if d > best:
        best, bi = d, i
i = bi
m = idx[T["i"][idx] == i]
fc = np.array([front_group(k) == "C" for k in m])
cc = BY[(tk, "C-C")]
fig, axes = plt.subplots(1, 3, figsize=(12, 4.2))
panel(axes[0], tk, i, m[fc], "A with C, C starts at the front end")
panel(axes[1], tk, i, m[~fc], "A with C, A starts at the front end")
panel(axes[2], tk, i, np.concatenate([cc[T["i"][cc] == i], BY[(tk, "C-C own")][T["i"][BY[(tk, "C-C own")]] == i]]), "C with C")
lib.outcome_legend(axes[2], loc="lower right")
fig.suptitle(f"1 obstacle, scene {i}: C (only ever led in training) at the front end or at the rear end", y=1.0, fontsize=10)
fig.tight_layout()
fig.savefig(lib.FIG / f"P2_T1_C_front_or_rear_scene{i}.png")
plt.close(fig)
choices.append({"figure": "P2_T1", "task": tk, "scene": i, "rule": "largest success(C in front) - success(A in front), |cos|>0.7", "value": round(float(best), 3)})

# ---- P3: B x D near the goal -----------------------------------------------------------------------------------
tk = "T1"
idx = BY[(tk, "B-D")]
k4 = idx[(e0[idx] == "keep_s4") | (e1[idx] == "keep_s4")]
cnt = Counter(int(T["i"][k]) for k in k4 if out[k] == "timeout")
top = [i for i, _ in cnt.most_common(4)]
fig, axes = plt.subplots(2, 4, figsize=(14, 7))
for j, i in enumerate(top):
    sc = SC[tk][i]
    gx, gy = sc["goal"]
    for row, (runs, lab) in enumerate(((("keep_s4",), "keep_s4 with the four D runs"), (("keep_s1",), "keep_s1 with the four D runs"))):
        m = idx[(T["i"][idx] == i) & (np.isin(e0[idx], runs) | np.isin(e1[idx], runs))]
        panel(axes[row, j], tk, i, m, f"scene {i}: {lab}", zoom=(gx - 1.3, gx + 1.3, gy - 1.3, gy + 1.3), lw=0.9)
        axes[row, j].plot([gx - 1.2, gx - 0.2], [gy - 1.2, gy - 1.2], "k-", lw=2)
        axes[row, j].text(gx - 0.7, gy - 1.13, "1 m", ha="center", fontsize=7)
lib.outcome_legend(axes[1, 3], loc="upper right")
fig.suptitle("B with D, 1 obstacle: the last metre. Dashed circle = the 0.25 m the bar centre must rest in for 2 s. "
             "Time-outs end outside it (circle marker = where the bar was at 45 s)", y=1.0, fontsize=10)
fig.tight_layout()
fig.savefig(lib.FIG / "P3_T1_BD_goal_zoom.png")
plt.close(fig)
choices.append({"figure": "P3_T1", "task": tk, "scene": " ".join(map(str, top)), "rule": "four scenes with the most keep_s4 x D time-outs", "value": " ".join(str(cnt[i]) for i in top)})

# ---- P4: typical failures -----------------------------------------------------------------------------------------
SPEC = [("T8", "B-B", "collision", "B with B: collision"), ("T8", "A-B", "collision", "A with B: collision"),
        ("T8", "A-A", "collision", "A with A: collision"), ("T4", "D-D", "collision", "D with D: collision"),
        ("T1", "C-C", "detach", "C with C: bar torn loose"), ("T1", "A-C", "detach", "A with C: bar torn loose"),
        ("T1", "B+R_leads", "detach", "B with script R_leads: torn loose"), ("T4", "A+L_firm", "detach", "A with script L_firm: torn loose"),
        ("T1", "A+L_easy", "timeout", "A with script L_easy: time out"), ("T1", "B+R_follows", "timeout", "B with script R_follows: time out"),
        ("T8", "A-A", "timeout", "A with A: time out"), ("T1", "D+LH", "timeout", "D with validation robots: time out")]
fig, axes = plt.subplots(3, 4, figsize=(15, 11))
for ax, (tk, c, oc, lab) in zip(axes.ravel(), SPEC, strict=True):
    idx = BY[(tk, c)]
    cnt = Counter(int(T["i"][k]) for k in idx if out[k] == oc)
    i, nfail = cnt.most_common(1)[0]
    m = idx[T["i"][idx] == i]
    panel(ax, tk, i, m, f"{lab}\n{TN[tk]}, scene {i} (all {len(m)} trips of the pairing)")
    choices.append({"figure": "P4", "task": tk, "scene": i, "rule": f"scene with the most {oc} for {c}", "value": nfail})
lib.outcome_legend(axes[0, 3], loc="lower right")
fig.suptitle("Typical failures: for each pairing the scene with the most failures of its commonest kind", y=1.0, fontsize=11)
fig.tight_layout()
fig.savefig(lib.FIG / "P4_typical_failures.png")
plt.close(fig)

# ---- P5: early collisions -------------------------------------------------------------------------------------------
tk = "T1"
abd = np.nonzero((task == tk) & np.isin(g0, ("A", "B", "D")) & np.isin(g1, ("A", "B", "D")))[0]
cnt = Counter(int(T["i"][k]) for k in abd if out[k] == "collision" and T["time"][k] < 6)
tot_early = sum(cnt.values())
top = [i for i, _ in cnt.most_common(4)]
fig, axes = plt.subplots(1, 4, figsize=(15, 4.3))
for ax, i in zip(axes, top, strict=True):
    sc = SC[tk][i]
    m = abd[T["i"][abd] == i]
    early = m[(out[m] == "collision") & (T["time"][m] < 6)]
    rest = m[~np.isin(m, early)]
    s = np.asarray(sc["start"]["bar_center"])
    lib.draw_scene(ax, sc, zoom=(s[0] - 3, s[0] + 3, s[1] - 3, s[1] + 3))
    for k in rest[:: max(1, len(rest) // 40)]:
        ax.plot(*path(k).T, color="#999999", lw=0.4, alpha=0.5, zorder=2)
    hit = Counter()
    for k in early:
        lib.draw_path(ax, path(k), "collision", lw=0.9)
        f = F[k]
        fs = "" if f["hit_front_at_start"] == "" else ("front" if f["hit_front_at_start"] == "1" else "rear")
        hit[(f["hit_group"] or f["hit_kind"], fs)] += 1
    ax.set_title(f"scene {i}: {len(early)} of {len(m)} trips collide before 6 s\nwho hit: " + ", ".join(f"{a} {b} x{n}".replace("  ", " ") for (a, b), n in hit.most_common(3)), fontsize=8)
    ax.plot([s[0] - 2.8, s[0] - 1.8], [s[1] - 2.8, s[1] - 2.8], "k-", lw=2)
    ax.text(s[0] - 2.3, s[1] - 2.7, "1 m", ha="center", fontsize=7)
fig.suptitle(f"1 obstacle, trips among A, B and D: the four scenes with the most collisions before 6 s "
             f"({sum(cnt[i] for i in top)} of all {tot_early}); grey = a sample of the other trips of the scene", y=1.0, fontsize=10)
fig.tight_layout()
fig.savefig(lib.FIG / "P5_T1_early_collisions.png")
plt.close(fig)
choices.append({"figure": "P5_T1", "task": tk, "scene": " ".join(map(str, top)), "rule": "most collisions before 6 s among A, B, D", "value": " ".join(str(cnt[i]) for i in top)})

# ---- P6: whose side ----------------------------------------------------------------------------------------------------
tk = "T1"
own = {}
for k in np.nonzero((task == tk) & (e0 == e1))[0]:
    own[(e0[k], int(T["i"][k]))] = int(SIDES[k, 0])
M = lib.meta()
Aruns, Bruns = M["groups"]["A Ryan final"], M["groups"]["B Lucas final"]
cands = []
idx = BY[(tk, "A-B")]
for i in range(64):
    if SC[tk][i]["route"]["n_decisions"] != 1:
        continue
    sa = {own[(r, i)] for r in Aruns}
    sb = {own[(r, i)] for r in Bruns}
    if len(sa) == 1 and len(sb) == 1 and 0 not in sa and 0 not in sb and sa != sb:
        m = idx[T["i"][idx] == i]
        cands.append((int((SIDES[m, 0] != 0).sum()), i, next(iter(sa)), next(iter(sb))))
cands.sort(reverse=True)
if cands:
    _, i, sa, sb = cands[0]
    m = idx[T["i"][idx] == i]
    fa = np.array([front_group(k) == "A" for k in m])
    fb = np.array([front_group(k) == "B" for k in m])
    ao, bo = BY[(tk, "A-A own")], BY[(tk, "B-B own")]
    fig, axes = plt.subplots(1, 4, figsize=(15, 4.2))
    panel(axes[0], tk, i, ao[T["i"][ao] == i], "A with its own copy (4 runs)")
    panel(axes[1], tk, i, bo[T["i"][bo] == i], "B with its own copy (4 runs)")
    if fa.any():
        took_b = int((SIDES[m[fa], 0] == sb).sum())
        panel(axes[2], tk, i, m[fa], f"A with B, A starts in front\n{took_b}/{int(fa.sum())} pass on the side B's own pairs take")
        took_b = int((SIDES[m[fb], 0] == sb).sum())
        panel(axes[3], tk, i, m[fb], f"A with B, B starts in front\n{took_b}/{int(fb.sum())} pass on the side B's own pairs take")
    else:
        took_b = int((SIDES[m, 0] == sb).sum())
        panel(axes[2], tk, i, m[: len(m) // 2], f"A with B, seat order 1 (bar across at the start)")
        panel(axes[3], tk, i, m[len(m) // 2:], f"A with B, seat order 2; {took_b}/{len(m)} of all pass on B's side")
    lib.outcome_legend(axes[3], loc="lower right")
    fig.suptitle(f"1 obstacle, scene {i}: the own-copy pairs of A and of B pass the obstacle on different sides. Which side does the mixed pair take?", y=1.0, fontsize=10)
    fig.tight_layout()
    fig.savefig(lib.FIG / f"P6_T1_whose_side_scene{i}.png")
    plt.close(fig)
    choices.append({"figure": "P6_T1", "task": tk, "scene": i, "rule": "one decision, all A own pairs one side, all B own pairs the other; most A x B trips passed", "value": len(cands)})
lib.write_csv(lib.TAB / "path_fig_choices.csv", choices)
for c in choices:
    print(c)
