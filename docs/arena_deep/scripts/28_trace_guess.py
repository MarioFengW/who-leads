# Run: ~/agent-workbench/worktrees/who-leads/unified-env/.venv/bin/python ~/agent-workbench/scratch/who-leads/orch/arena_deep/scripts/28_trace_guess.py [STAGE_DIR ...]
"""Trace item 8: how good is the guess head of group B (keep_s1 to s4)?

The head gives, at every decision, B's guess of the partner's mean action (forward, left, turn) over the next 25 decisions (1 s),
in B's own bar frame. B never acts on it. The partner's action is stored in the partner's frame, which is B's frame turned by half
a turn: forward and left change sign, turn does not. So the target at row k is (-ax, -ay, turn) of the partner's mean action over
rows k+1..k+5 (clipped to [-1, 1]); rows nearer than 1 s to the end have no target.
Per partner (a design letter, or the id of a script, practice or validation robot; own copies kept as "B own copy") and per part
of the action: the correlation between guess and target over all rows, R2 = 1 - sum (target - guess)^2 / sum (target - mean)^2,
and for comparison the R2 of two guesses that need no model: "same as the last second" (the partner's mean action over rows
k-4..k) and "same as my own action" (B's own mean action over rows k-4..k: a partner that asks for the bar motion B asks for).
The seats of this run are not mirrored (meta "mirrored" is false for every keep seat; the script stops if it meets one that is). Also by the position of B (front, rear, across) and for rows far from the goal only.
Outputs: tables/tr_guess.csv, tr_guess_by_position.csv.
"""
from collections import defaultdict

import numpy as np
import tracelib as tl

PARTS = ("forward", "left", "turn")
SIGN = np.array([-1.0, -1.0, 1.0])


class Acc:
    """Sums for correlation and R2 of several predictors against one target, per action part."""

    def __init__(self):
        self.n = 0
        self.t = np.zeros(3)
        self.tt = np.zeros(3)
        self.p = defaultdict(lambda: [np.zeros(3), np.zeros(3), np.zeros(3), np.zeros(3)])  # sum p, sum pp, sum pt, sum (t - p)^2

    def add(self, target, preds):
        self.n += len(target)
        self.t += target.sum(0)
        self.tt += (target * target).sum(0)
        for k, p in preds.items():
            a = self.p[k]
            a[0] += p.sum(0)
            a[1] += (p * p).sum(0)
            a[2] += (p * target).sum(0)
            a[3] += ((target - p) ** 2).sum(0)

    def rows(self):
        n = self.n
        var_t = self.tt / n - (self.t / n) ** 2
        out = {}
        for k, (sp, spp, spt, sse) in self.p.items():
            cov = spt / n - (sp / n) * (self.t / n)
            var_p = spp / n - (sp / n) ** 2
            out[k] = (cov / np.sqrt(np.maximum(var_p * var_t, 1e-12)), 1 - (sse / n) / np.maximum(var_t, 1e-12))
        return out, np.sqrt(var_t)


STAGES = tl.all_stages()
print("stages:", [str(x) for x in STAGES])
A = defaultdict(Acc)
for meta, scenes, trips in tl.cells(STAGES, want=lambda a, b: "B" in (a, b)):
    for trip in trips:
        if "guess" not in trip or len(trip["t"]) < 12:
            continue
        g = tl.seat_groups(meta, trip)
        fs, _ = tl.start_front(trip, scenes[trip["i"]])
        am = np.clip(trip["action_mean"].astype(float), -1, 1)
        n = len(am)
        cs = np.cumsum(np.nan_to_num(am), axis=0)
        gd = trip["goal_dist"].astype(float)
        own = trip["ends"][0] == trip["ends"][1]
        for seat in (0, 1):
            if g[seat] != "B":
                continue
            gs = trip["guess"][:, seat].astype(float)
            if np.isnan(gs[1:]).all():
                continue
            assert not meta["seats"][trip["ends"][seat]].get("mirrored", False), "a mirrored seat: the target's signs must be worked out first"
            p = 1 - seat
            ks = np.arange(5, n - 5)  # rows with 1 s behind (rows k-4..k) and 1 s ahead (rows k+1..k+5)
            ks = ks[~np.isnan(gs[ks]).any(1)]
            if not len(ks):
                continue
            fut = (cs[ks + 5, p] - cs[ks, p]) / 5 * SIGN
            past = (cs[ks, p] - cs[ks - 5, p]) / 5 * SIGN
            mine = (cs[ks, seat] - cs[ks - 5, seat]) / 5  # a partner that asks for the bar motion B asks for has exactly B's own action in B's frame
            preds = {"guess": gs[ks], "same as the last second": past, "same as my own action": mine}
            partner = "B own copy" if own else (g[p] if g[p] in "ABCD" else trip["ends"][p])
            pos = "across" if fs < 0 else "front" if fs == seat else "rear"
            far = gd[ks] > 1.0
            for key in ((partner, "any", "all rows"), (partner, pos, "all rows"), ("all partners", "any", "all rows"), (partner, "any", "farther than 1 m from the goal"),
                        ("all partners", "any", "farther than 1 m from the goal")):
                m = far if key[2].startswith("farther") else slice(None)
                A[key].add(fut[m], {k: v[m] for k, v in preds.items()})
out = []
for (partner, pos, rows), acc in sorted(A.items()):
    res, sd = acc.rows()
    row = {"partner": partner, "b_position": pos, "rows_taken": rows, "rows": acc.n}
    for j, part in enumerate(PARTS):
        row[f"{part}_target_sd"] = float(sd[j])
        for k, (corr, r2) in res.items():
            nm = k.replace(" ", "_")
            row[f"{part}_corr_{nm}"] = float(corr[j])
            row[f"{part}_r2_{nm}"] = float(r2[j])
    out.append(row)
tl.write_csv(tl.TAB / "tr_guess.csv", [r for r in out if r["b_position"] == "any"])
tl.write_csv(tl.TAB / "tr_guess_by_position.csv", [r for r in out if r["b_position"] != "any"])
for r in out:
    if r["b_position"] == "any" and r["rows_taken"] == "all rows":
        print(f"{r['partner']:13s} rows {r['rows']:8d} " + " | ".join(
            f"{part}: sd {r[part + '_target_sd']:.2f} guess r {r[part + '_corr_guess']:+.2f} R2 {r[part + '_r2_guess']:+.2f} last-s R2 {r[part + '_r2_same_as_the_last_second']:+.2f} own R2 {r[part + '_r2_same_as_my_own_action']:+.2f}" for part in PARTS))
