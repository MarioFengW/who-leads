# Run: ~/agent-workbench/worktrees/who-leads/unified-env/.venv/bin/python ~/agent-workbench/scratch/who-leads/orch/arena_deep/scripts/17_findings_numbers.py
"""Second digest for FINDINGS.md: the rows of the summary tables that the findings quote, printed
compactly into tables/findings_numbers.txt. Reads only tables/*.csv; computes nothing new except
sums over rows that are named in the output."""
import csv
import os

T = os.path.expanduser("~/agent-workbench/scratch/who-leads/orch/arena_deep/tables")
out = []


def rows(name):
    with open(os.path.join(T, name + ".csv")) as f:
        return list(csv.DictReader(f))


def say(*a):
    s = " ".join(str(x) for x in a)
    out.append(s)


def pick(r, keys):
    return " ".join(f"{k}={r[k]}" for k in keys)


MAIN = ["A-A", "A-A own", "B-B", "B-B own", "D-D", "D-D own", "A-B", "A-D", "B-D", "A-C", "B-C", "C-D", "C-C", "C-C own"]
EXTRA = ["A+LH", "B+LH", "D+LH", "C+LH", "A+LP", "B+LP", "A+RS", "B+RS", "A+LS", "B+LS",
         "A+R_leads", "B+R_leads", "A+R_follows", "B+R_follows", "A+R_passive", "B+R_passive",
         "A+R_insists", "B+R_insists", "A+L_easy", "B+L_easy", "D+L_easy", "A+L_firm", "B+L_firm", "D+L_firm",
         "A+R_switch_A", "B+R_switch_A", "A+R_switch_B", "B+R_switch_B"]

say("## pairing_outcomes (n, shares success/collision/detach/timeout)")
for r in rows("pairing_outcomes"):
    if r["class"] in MAIN + EXTRA:
        say(r["task"], r["class"], pick(r, ["n", "success_share", "collision_share", "detach_share", "timeout_share", "fail_time_median"]))

say("## front_rear_classes for pairs with C and for A-B, A-D, B-D")
for r in rows("front_rear_classes"):
    if r["class"] in ["A-C", "B-C", "C-D", "A-B", "A-D", "B-D", "A-A", "B-B", "D-D", "C-C"]:
        say(r["task"], r["class"], pick(r, ["front", "front_is", "n", "scenes", "success_share", "collision_share", "detach_share", "timeout_share"]))

say("## collision_where")
for r in rows("collision_where"):
    if r["class"] in MAIN:
        say(r["task"], r["class"], pick(r, ["collisions", "time_p25", "time_p50", "time_p75", "share_before_6s", "prog_p50", "end_speed_p50", "share_end_speed_above_0.35", "first_obstacle_share", "ahead", "beside", "behind"]))

say("## collision_who")
tot = {}
for r in rows("collision_who"):
    if r["class"] in MAIN:
        say(r["task"], r["class"], pick(r, ["trips", "collisions", "first", "second", "first_robot_hits", "second_robot_hits", "bar_hits", "bar_share", "first_share_of_robot_hits", "first_hit_per_trip", "second_hit_per_trip"]))

say("## early_collisions")
for r in rows("early_collisions"):
    if r["class"] in MAIN:
        say(r["task"], r["class"], pick(r, ["trips", "early_collisions", "share_of_trips", "share_of_collisions", "hitter_front_at_start", "first_obstacle_share", "scenes_with_early"]))

say("## timeout_classes")
for r in rows("timeout_classes"):
    if r["class"] in MAIN + EXTRA and int(r["timeouts"]) > 0:
        say(r["task"], r["class"], pick(r, ["trips", "timeouts", "never_left", "at_goal_unsettled", "stalled", "wandering", "on_the_way", "parked_outside", "inside_moving", "creeping_or_circling", "goal_dist_end_p50"]))
say("## timeout_totals")
for r in rows("timeout_totals"):
    say(pick(r, list(r.keys())))

say("## sides_conflict (all rows)")
for r in rows("sides_conflict"):
    say(pick(r, list(r.keys())))
say("## sides_shorter_own (all rows)")
for r in rows("sides_shorter_own"):
    say(pick(r, list(r.keys())))
say("## sides_classes")
for r in rows("sides_classes"):
    if r["class"] in MAIN + EXTRA:
        say(r["task"], r["class"], pick(r, ["trips_choice", "scenes", "not_passed_share", "passed", "shorter_share_of_passed", "success_if_shorter", "success_if_longer", "changed_side_share", "n_changed"]))

say("## paired_moves")
for r in rows("paired_moves"):
    if (r["class_1"], r["class_2"]) in [("A-B", "A-A"), ("A-B", "B-B"), ("A-A", "B-B"), ("A-D", "A-A"), ("A-D", "D-D"), ("B-D", "B-B")]:
        say(r["task"], r["class_1"], "minus", r["class_2"], pick(r, ["measure", "scenes", "trips_1", "trips_2", "mean_1", "mean_2", "diff", "lo95", "hi95"]))

for name in ["variance_split", "scene_special", "logit_blocks", "scene_feature_corr", "seat_effect"]:
    say("##", name, "(all rows)")
    for r in rows(name):
        say(pick(r, list(r.keys())))

say("## detach_summary")
for r in rows("detach_summary"):
    if r["class"] in MAIN and int(r["detach"]) > 0:
        say(r["task"], r["class"], pick(r, ["trips", "detach", "time_p25", "time_p50", "time_p75", "share_before_3s", "prog_p50", "end_speed_p50", "speed_change_p50", "turn_p50", "turn_above_30_share", "near_obstacle_share", "named_robot1_share"]))

say("## run_outliers: the 25 largest |odd_minus_siblings|")
ro = rows("run_outliers")
ro.sort(key=lambda r: -abs(float(r["odd_minus_siblings"] or 0)))
for r in ro[:25]:
    say(pick(r, list(r.keys())))

say("## bd_by_run summed over the four PLB runs, per keep run")
agg = {}
for r in rows("bd_by_run"):
    k = (r["task"], r["keep"])
    a = agg.setdefault(k, {})
    for c in ["n", "success", "collision", "detach", "timeout", "parked_outside", "inside_moving", "creeping_or_circling", "wandering", "on_the_way"]:
        a[c] = a.get(c, 0) + int(r[c])
for k, a in sorted(agg.items()):
    say(k[0], k[1], " ".join(f"{c}={v}" for c, v in a.items()), "success_share=%.4f timeout_share=%.4f" % (a["success"] / a["n"], a["timeout"] / a["n"]))
say("## bd_by_run per PLB run (summed over keep runs)")
agg = {}
for r in rows("bd_by_run"):
    k = (r["task"], r["plb"])
    a = agg.setdefault(k, {})
    for c in ["n", "success", "collision", "detach", "timeout"]:
        a[c] = a.get(c, 0) + int(r[c])
for k, a in sorted(agg.items()):
    say(k[0], k[1], " ".join(f"{c}={v}" for c, v in a.items()), "success_share=%.4f timeout_share=%.4f" % (a["success"] / a["n"], a["timeout"] / a["n"]))

say("## bd_goal_phase summed per run_1 for pairings B-D, B-B, A-B")
agg = {}
for r in rows("bd_goal_phase"):
    if r["pairing"] in ["B-D", "B-B", "A-B", "A-D", "D-D"]:
        for who in (["run_1", "run_2"] if r["pairing"] in ["B-B", "D-D"] else ["run_1"] if r["pairing"] == "B-D" else ["run_2"] if r["pairing"] == "A-B" else ["run_2"]):
            k = (r["task"], r["pairing"], r[who])
            a = agg.setdefault(k, {})
            for c in ["trips", "reached_1m", "settled", "timeout_after_reaching"]:
                a[c] = a.get(c, 0) + int(r[c])
for k, a in sorted(agg.items()):
    say(*k, " ".join(f"{c}={v}" for c, v in a.items()), "settled_share_of_reached=%.4f" % (a["settled"] / max(1, a["reached_1m"])))
say("## bd_goal_phase B-D rows of T1 (not settled: distances)")
for r in rows("bd_goal_phase"):
    if r["pairing"] == "B-D" and r["task"] == "T1":
        say(pick(r, list(r.keys())))

say("## pairing_measures of successes (main classes)")
for r in rows("pairing_measures"):
    if r["class"] in ["A-A", "B-B", "D-D", "A-B", "A-D", "B-D", "A-C"] and r["outcome"] == "success":
        say(r["task"], r["class"], pick(r, ["measure", "n", "mean", "p10", "p50", "p90"]))

say("## event_aligned_speed (mean bar speed at seconds before the end)")
for r in rows("event_aligned_speed"):
    if r["class"] in ["A-A", "B-B", "A-B", "B-D", "A-C", "C-C"] and r["t"] in ["-5.9", "-3.9", "-1.9", "-0.9", "-0.5", "-0.1"]:
        say(pick(r, list(r.keys())))

say("## front_hit_rates partner=any")
for r in rows("front_hit_rates"):
    if r["partner"] == "any":
        say(pick(r, list(r.keys())))

say("## arena.csv: trips per partner robot (practice and validation robots) and task, summed over the 14 robots under test")
ac = os.path.expanduser("~/agent-workbench/scratch/who-leads/orch/arena_out_2026/arena.csv")
cnt = {}
cells = {}
with open(ac) as f:
    for r in csv.DictReader(f):
        cells[r["task"]] = cells.get(r["task"], 0) + (1 if r["row_seat"] in ("both", "0") else 0)
        if r["col_id"].startswith("G"):
            k = (r["task"], r["col_group"], r["col_id"])
            cnt[k] = cnt.get(k, 0) + int(r["n"])
for k, v in sorted(cnt.items()):
    say(*k, v)
say("lines of arena.csv with row_seat both or 0, per task:", cells)

with open(os.path.join(T, "findings_numbers.txt"), "w") as f:
    f.write("\n".join(out) + "\n")
print(len(out), "lines ->", os.path.join(T, "findings_numbers.txt"))
