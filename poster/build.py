"""Build the A0 poster: fill numbers into poster.src.html, print to PDF with headless Chrome,
check the result. Every number on the poster comes from data/pairs.csv through figs/agg.py or
from NUMBERS_FIXED below (results of teammates, each with its source).

    python poster/build.py            # writes poster/out/poster.pdf, preview-1.png
    python poster/build.py --arena DIR --out DIR2   # arena files from another folder (rehearsal)

The arena section is drawn from data/arena/ (arena.csv, arena_meta.json, arena_sides.csv, and
arena_stats.json made from the trip files by figs/arena_stats.py). While that folder is empty the
figures have empty cells and the section says so; a folder with only some of the four files is refused.
Simulated files ("SIMULATED": true in either json) are refused without --out, and the sheet is watermarked.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import statistics
import subprocess
import sys
from decimal import Decimal
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "figs"))
import fig_arena  # noqa: E402
import fig_bcard  # noqa: E402
import fig_inside  # noqa: E402
import fig_questions  # noqa: E402
from agg import AUDIT, CONFIRM, EXAM, by_family, load, outcome_mix, per_seed  # noqa: E402

OUT = HERE / "out"

# Results not in pairs.csv. Source after each.
NUMBERS_FIXED = {
    # Mario, cross-team run of Dec 24: origin/feat/cross-team-ablations experiments/cross_team/results/report.md
    "x_T1": "92", "x_T4": "45", "x_T8": "6", "x_trips": "1,024", "x_plain": "2",
    # Mario, handover imitation: rpl-bimanual-chunk-commitment figures/poster/poster_numbers.md
    "ho_come_a": "31", "ho_come_b": "91", "ho_stay_a": "7", "ho_stay_b": "95",
    # Sean, pot carry with two arms, 3 seeds: origin/S3an0211/coop-lift-robofactory (6c383c6)
    # experiments/coop_lift/RESULTS.md, table "BC-13 ... 64 +- 1%" and "RL ... 89 +- 2%"
    "pot_a": "64", "pot_b": "89",
    # Sean, sharing past commands between two arms (Diffusion Policy on RoboFactory): origin/S3an0211/coop-lift-robofactory
    # (6c383c6) experiments/robofactory_xpair/results/communication/results.md, table "Independent / Command sharing /
    # Centralized": Stack Cube 6/50, 3/50, 29/50; Place Food 14/50, 16/50, 9/50; same 50 scenes, one training seed
    "sh_stack_ind": "12", "sh_stack_share": "6", "sh_stack_one": "58",
    "sh_food_ind": "28", "sh_food_share": "32", "sh_food_one": "18", "sh_scenes": "50", "sh_runs": "1",
    # same file: 3 seeds, 8 partners, "n = 30 per partner"
    "pot_runs": "3", "pot_trips": "720",
    # Mario, same file as above (origin/main 1751b60): 3 receiver x 3 giver seeds x 100 episodes per cell
    "ho_trips": "900",
    # Lucas, training command of B (V3_MB_keep_s*/cmd.txt, read in orch/arena_info/ARENA_INFO.md section 1):
    # 16 lanes = 4 with an earlier robot, 2 with the script "easy", the rest with its own copy; --reader 5
    "b_lanes": "16", "b_lanes_own": "10", "b_lanes_robots": "4", "b_lanes_script": "2", "b_memory_s": "5",
    # same command: guess_ahead 25 decisions at 25 per second (ARENA_INFO.md section 3); the target is the partner's
    # mean action over that window, never an input (src/who_leads/envs/tidycarry/guess.py)
    "b_guess_s": "1",
    # Lucas, the two versions before B. Room counts from their training commands (V3_G2_LG_s1/cmd.txt and
    # V3_MA_LGM_B_s1/cmd.txt) and the run ledger docs/carry3d/runs/ledger.jsonl (launch lines of Dec 20 17:16, Dec 22
    # 06:57, Dec 24 02:32). Version 1 = V3_G2_LG: one obstacle; start V3_G1_stack_s30 (15M steps on an empty floor + 85M with one obstacle, own copy);
    # 16 lanes = 4 with the earlier robots s31, s32, s33, 6 with scripts (easy:2, firm:2, mild:1, changer:1, wrong:1),
    # 6 own copy; --reader 5, --guess-coef 0.5; 50M. Version 2 = V3_MA_LGM_B ("v1" in ARMS below): three tasks; start
    # V3_GP_all_s30 (100M more, own copy); 7 lanes with the earlier robots g31 and all_s65, 3 with the script easy,
    # 6 own copy; no --r-strain; 50M. B = V3_MB_keep goes on from the same V3_GP_all_s30, not from version 2.
    "p1_own": "6", "p1_robots": "4", "p1_script": "6", "p1_pool": "3", "p1_kinds": "5", "p1_date": "Dec 20",
    "p2_own": "6", "p2_robots": "7", "p2_script": "3", "p2_pool": "2", "p2_date": "Dec 22", "p3_date": "Dec 24",
    "p_start1": "100", "p_start2": "100",
    # version 1 with robots it never met, ledger result of Dec 21 00:02: final models of its two runs with six such
    # robots, one obstacle, 157/384 and 159/384; its start robot with the same six 7/384
    "p1_str": "41", "p1_start": "2",
    # same command: --robot-steps 50000000 (and "net": "256,256", the same two layers as A's network below)
    "b_steps": "50",
    # Ryan, small experiment 1 of his diagnosis report of Dec 27 and his card "With a helper that never resists, the bar
    # keeps turning" (384 trips each in 48 new rooms, scene key 1228; his own files, not in this repo): A with Lucas's
    # script "easy" (the eager helper) 7% [3, 12]; the same script made to stop the bar's turning at the goal 49% [35, 63].
    # His card adds: with a passive partner 83%, so other causes remain.
    "ry_help": "7", "ry_help_fix": "49",
}

ARMS = {"ctl": "PL_B", "ours": "keep", "v1": "LGM_B", "plain": "plain", "nomem": "nomem", "nopool": "nopool"}


def numbers() -> dict[str, str]:
    rows = load()
    n: dict[str, str] = dict(NUMBERS_FIXED)
    for tag, arm in ARMS.items():
        for task in ("T1", "T4", "T8"):
            for what, w in (("own", "own"), ("partners", "str")):
                v = list(per_seed(rows, arm, task, what).values())
                if not v:
                    continue
                n[f"{tag}_{task}_{w}"] = f"{statistics.mean(v):.0f}"
                n[f"{tag}_{task}_{w}_1"] = f"{statistics.mean(v):.1f}"
                n[f"{tag}_{task}_{w}_sd"] = f"{statistics.stdev(v):.1f}" if len(v) > 1 else "-"
                n[f"{tag}_{task}_{w}_sd0"] = f"{statistics.stdev(v):.0f}" if len(v) > 1 else "-"
                n[f"{tag}_{task}_{w}_n"] = str(len(v))
    # eight obstacles, own pair: the best mean over training runs among every recipe scored on key 8
    t8 = {}
    for arm in sorted({r["arm"] for r in rows if r["source"] in EXAM and r["task"] == "T8"}):
        v = list(per_seed(rows, arm, "T8", "own").values())
        if v:
            t8[arm] = statistics.mean(v)
    assert len(t8) >= 19, t8
    n["t8_arms"], n["t8_own_best"] = str(len(t8)), f"{max(t8.values()):.0f}"
    # second starting robot (round 6 part 2): the same recipe (4 runs) and plain continuation (2)
    for tag, arm, k in (("p65", "p65", 4), ("b65", "RP_b65", 2)):
        for task in ("T1", "T4", "T8"):
            v = list(per_seed(rows, arm, task, "partners").values())
            assert len(v) == k, (arm, task, v)
            n[f"{tag}_{task}_str"] = f"{statistics.mean(v):.0f}"
        n[f"{tag}_runs"] = str(k)
    for task in ("T1", "T4", "T8"):  # held-out robots per task
        n[f"val_{task}"] = str(len(set(by_family(rows, "keep", task, EXAM)) - {"own"}))
    for tag in ("ctl", "ours", "v1"):  # fresh scenes (key 9); 4 runs each or no number
        for task in ("T1", "T4"):
            v = list(per_seed(rows, ARMS[tag], task, "partners", sources=CONFIRM).values())
            if len(v) == 4:
                n[f"{tag}_{task}_str_k9"] = f"{statistics.mean(v):.0f}"
    for tag in ("ctl", "ours"):
        for task in ("T1", "T8"):
            mix, _ = outcome_mix(rows, ARMS[tag], task, own=False)
            n[f"{tag}_{task}_agree"] = f"{mix['grip_lost'] + mix['at_goal_unsettled'] + mix['wandering'] + mix['stalled_partway']:.0f}"
            n[f"{tag}_{task}_hit"] = f"{mix['collided']:.0f}"
            own, _ = outcome_mix(rows, ARMS[tag], task, own=True)
            n[f"{tag}_{task}_hit_own"] = f"{own['collided']:.0f}"
    # validation partners: late-3; audit partners: the 48M mark only (the one mark every seed has)
    fam = {
        t: {**by_family(rows, ARMS[t], "T1", EXAM), **by_family(rows, ARMS[t], "T1", AUDIT, marks=("48",))}
        for t in ("ctl", "ours")
    }
    # box B: the lowest and highest of the four validation robots, and the control on the lowest one
    val = {t: {p: v for p, v in by_family(rows, ARMS[t], "T1", EXAM).items() if p != "own"} for t in ("ctl", "ours")}
    assert len(val["ours"]) == 4, val
    lo, hi = (f(val["ours"], key=lambda p: val["ours"][p][0]) for f in (min, max))
    better = [p for p in val["ours"] if val["ctl"][p][0] > val["ours"][p][0]]
    assert better == [lo], better  # "on one of them D does better"
    n["ours_val_lo"], n["ours_val_hi"] = f"{val['ours'][lo][0]:.0f}", f"{val['ours'][hi][0]:.0f}"
    n["ctl_val_at_lo"] = f"{val['ctl'][lo][0]:.0f}"
    v, k = by_family(rows, "b66", "T1", AUDIT, marks=("48",))["s64"]
    assert k == 4, k
    n["b66_fam_s64"] = f"{v:.0f}"
    for t in fam:
        for p, (v, _) in fam[t].items():
            n[f"{t}_fam_{p}"] = f"{v:.0f}"
    return n


def pct(x: float) -> str:
    """Share 0-1 as a whole percent, halves rounded up (0.745 -> 75, as Ryan's own text prints it)."""
    return str(int(Decimal(str(x)) * 100 + Decimal("0.5")))


def ryan_numbers() -> dict[str, str]:
    """Ryan's line, read only from the copy of his numbers.json (data/rolecarry/SOURCE.txt)."""
    d = json.loads((HERE / "data" / "rolecarry" / "numbers.json").read_text())
    roles, n = d["final_roles"], {}
    # columns: leads, (passive all the way), (leads then quits), follows, leader changes twice
    for tag, key in (("r", "Our policy (P5H, 4 seeds)"), ("r_led", "Only ever led (B640x4, 2 seeds)"),
                     ("r_fol", "Only follows (comply, script)")):
        v = roles[key]
        n[f"{tag}_leads"], n[f"{tag}_follows"], n[f"{tag}_twice"] = pct(v[0]), pct(v[3]), pct(v[4])
    lo, hi = d["final_intervals_95"]["P5H F>L>F"][1:]
    n["r_twice_lo"], n["r_twice_hi"] = pct(lo), pct(hi)
    sense = d["final_sensing_test"]
    n["r_yields"] = pct(sense["partner really pushes: yields within 3 s"])
    n["r_yields_fake"] = pct(next(v for k, v in sense.items() if k.startswith("of those same episodes")))
    by = {r[0]: r for r in d["journey_stage2"]["rows"]}  # development rooms: arm -> row, leads / follows at 7, 8
    for tag, arm in (("r_var", "S2P"), ("r_both", "S2IB")):
        n[f"{tag}_leads"], n[f"{tag}_follows"] = pct(by[arm][7]), pct(by[arm][8])
        n[f"{tag}_runs"] = str(by[arm][1])
    # the values Ryan's CONTEXT.md prints; a mismatch means the copy or the reading is wrong
    want = {"r_leads": "70", "r_follows": "75", "r_twice": "43", "r_twice_lo": "37", "r_twice_hi": "50",
            "r_led_leads": "47", "r_led_follows": "3", "r_led_twice": "9", "r_fol_leads": "0",
            "r_fol_follows": "71", "r_fol_twice": "0", "r_yields": "94", "r_yields_fake": "14",
            "r_var_leads": "1", "r_var_follows": "68", "r_both_leads": "60", "r_both_follows": "71"}
    bad = {k: (n[k], v) for k, v in want.items() if n[k] != v}
    assert not bad, bad
    n.update(ryan_facts(d))
    # spread over his training runs, from his per-run file; the means must be the ones above
    per = {(r["arm"], r["seed"], r["partner_script"]): r for r in
           csv.DictReader((HERE / "data" / "rolecarry" / "final_by_seed.csv").open())}
    for tag, arm in (("r", "P5H"), ("r_led", "B640x4")):
        seeds = sorted({s for a, s, _ in per if a == arm})
        n[f"{tag}_runs"] = str(len(seeds))
        for what, cols in (("leads", (("follower", "success"), ("leader>follower", "success"))),
                           ("follows", (("detour_strong", "took_partners_way"),)), ("twice", (("F>L>F", "success"),))):
            v = [100 * statistics.mean(float(per[arm, s, script][col]) for script, col in cols) for s in seeds]
            assert abs(statistics.mean(v) - float(n[f"{tag}_{what}"])) < 0.6, (tag, what, v)
            n[f"{tag}_{what}_sd"] = f"{statistics.stdev(v):.0f}"
    return n


def ryan_facts(d: dict) -> dict[str, str]:
    """The shared set-up and A's training partners, from his setup, method and evaluation blocks."""
    s, mix = d["setup"], d["method"]["partner_mix"]
    n = {"bar_m": s["bar_m"], "limit_s": s["time_limit_s"], "grip_N": s["wrist_limit_N"], "see_m": s["obstacle_range_m"],
         "r_games": d["evaluation"]["episodes_per_seed_and_row"]}
    # Half of the leading partners are firm, half gentle or tapping: src/who_leads/rolecarry/partners.py,
    # pool "axis" (`LEADER if rng.random() < 0.5 else STEER`), the pool in all four P5H config.json
    n["mix_firm"] = n["mix_gentle"] = pct(mix["leads"] / 2)
    n["mix_passive"], n["mix_hesitate"] = pct(mix["passive"]), pct(mix["hesitates"])
    assert mix["share of passive partners who take over later"] == 0.5  # "half take over later"
    # how A is trained (his method block): decisions in millions, rooms at once, the network both designs use
    m = d["method"]
    n["a_dec"], n["a_dec2"], n["a_rooms"] = round(m["decisions"] / 1e6), round(m["then_decisions"] / 1e6), m["parallel_rooms"]
    n["net_layers"], n["net_units"] = re.fullmatch(r"MLP, (\d+) hidden layers of (\d+)", m["network"]).groups()
    assert (n["net_layers"], n["net_units"]) == ("2", "256")  # B's command: "net": "256,256"
    return {k: str(v) for k, v in n.items()}


PENDING = ('<b class="bad">PENDING: no arena data yet.</b> Every cell will hold success % &uarr;, mean &plusmn; s.d. over the row '
           "robot's training runs.")


ARENA_FILES = ("arena.csv", "arena_meta.json", "arena_sides.csv", "arena_stats.json")


def check_arena(folder: Path, inside: bool) -> None:
    """All four files or none; real data only inside poster/; the stats belong to the other files."""
    have = [f for f in ARENA_FILES if (folder / f).exists()]
    if not have:
        return
    if len(have) < len(ARENA_FILES):
        sys.exit(f"build: {folder} has only {have}, not {ARENA_FILES}")
    meta, stats = (json.loads((folder / f).read_text()) for f in ("arena_meta.json", "arena_stats.json"))
    simulated = [bool(d.get("SIMULATED")) for d in (meta, stats)]
    if any(simulated) and inside:
        sys.exit("build: simulated arena data needs --arena and --out folders outside poster/")
    src = stats["source"]
    if simulated[0] != simulated[1] or any(src[k] != meta["manifest"][k] for k in ("key", "commit", "config_sha256")):
        sys.exit("build: arena_stats.json was made from another arena than arena_meta.json")
    rows, _ = fig_arena.load(folder)
    for task in stats["tasks"]:  # both ways of counting must agree in every cell of the 4 x 4 tables
        for pair, p in stats["pairs"][task].items():
            g, h = pair.split(" | ")
            mean, sd = fig_arena.rate(rows, [task], g, h, "col_group")
            if abs(mean - p["mean"]) > 0.01 or abs(sd - p["sd"]) > 0.01:
                sys.exit(f"build: {task} {pair}: arena.csv gives {mean:.2f}, arena_stats.json {p['mean']:.2f}")


def front_tokens(folder: Path, meta) -> dict[str, str]:
    """Success by who starts at the front end of the bar (figs/arena_front.py; a look made after the results were opened)."""
    names = ("fr_ab", "fr_ba", "fr_hit_ab", "fr_hit_ba", "fr_scenes", "fr_of", "fr_angle", "st_B_lo", "st_B_hi", "st_D_lo", "st_D_hi", "st_arr_B", "st_arr_D", "st_m", "in_near", "in_trips",
             "fr_ab_last", "fr_ba_last", "wy_b", "wy_d", "wy_torn")
    f = folder / "arena_front.json"
    if not meta or not f.exists():
        return {k: "(pending)" for k in names}
    d = json.loads(f.read_text())
    if any(d["source"][k] != meta["manifest"][k] for k in ("key", "commit", "config_sha256")):
        sys.exit("build: arena_front.json was made from another arena than arena_meta.json")
    tasks = list(d["pairs"])
    per = lambda f: "&nbsp;/&nbsp;".join(str(round(f(t))) for t in tasks)
    return {"fr_ab": per(lambda t: d["pairs"][t]["A in front of B"]["rate"]), "fr_ba": per(lambda t: d["pairs"][t]["B in front of A"]["rate"]),
            "fr_scenes": "&nbsp;/&nbsp;".join(str(d["scenes_with_front"][t]) for t in tasks), "fr_of": str(meta["scenes_per_task"]),
            "fr_hit_ab": per(lambda t: d["pairs"][t]["A in front of B"]["front_hit_rate"]),
            "fr_hit_ba": per(lambda t: d["pairs"][t]["B in front of A"]["front_hit_rate"]),
            "fr_angle": str(round(math.degrees(math.acos(d["along"])))),
            # "Looking inside the arena": of all time-outs of the run, the share ending near the goal; the trips read
            "in_near": str(round(100 * d["timeouts"]["near_goal"] / d["timeouts"]["trips"])), "in_trips": f"{d['trips_read']:,}",
            "fr_ab_last": str(round(d["pairs"][tasks[-1]]["A in front of B"]["rate"])), "fr_ba_last": str(round(d["pairs"][tasks[-1]]["B in front of A"]["rate"])),
            } | way_tokens(d) | settle_tokens(d, tasks, per)


def way_tokens(d) -> dict[str, str]:
    """Trips where A and its partner each prefer another side of the first obstacle (look "ways"): the share that goes the
    partner's side among the trips that pass it, and the share of all such trips where the bar is torn loose."""
    n = {}
    for tag, pair in (("b", "A with B"), ("d", "A with D")):
        w = d["ways"][pair]["all"]
        n[f"wy_{tag}"] = str(round(100 * (1 - w["on_first"] / w["passed"])))
    w = d["ways"]["A with B"]["all"]
    n["wy_torn"] = str(round(100 * w["torn_loose"] / w["sides_differ"]))
    return n


def settle_tokens(d, tasks, per) -> dict[str, str]:
    """B and its control D with the held-out robots (never met by either): arrivals near the goal, and successes among them."""
    n = {"st_m": f"{d['arrived_m']:g}"}
    for x in "BD":
        row = lambda t: d["settle"][t][f"{x} with Lucas held-out robot"]
        settled = [round(row(t)["settled_of_arrived"]) for t in tasks]
        n |= {f"st_{x}_lo": str(min(settled)), f"st_{x}_hi": str(max(settled)), f"st_arr_{x}": per(lambda t: row(t)["arrived_rate"])}
    return n


def arena_tokens(folder: Path, figs: Path) -> dict[str, str]:
    """Draws the arena figures into `figs`; the texts that depend on whether there is data."""
    meta = fig_arena.draw(folder, figs)
    _, texts = fig_questions.draw(folder, figs)
    fig_inside.draw(folder, figs)
    n = texts | {"arena_figs": figs.as_uri(), "watermark": "", "arena_state": PENDING, "draft_note": "The arena has no data yet."}
    n |= front_tokens(folder, meta)
    if meta:
        n["arena_state"] = ("Success % &uarr;, mean &plusmn; s.d. over the row robot's training runs, both ends of the bar, "
                            f"{meta['scenes_per_task']} fresh scenes per task.")
        n["draft_note"] = "Arena filled in."
        if meta.get("SIMULATED"):
            n["draft_note"] = "SIMULATED ARENA DATA, layout rehearsal."
            n["watermark"] = "".join(f'<div class="wm" style="top:{y}mm">SIMULATED DATA</div>' for y in (330, 620, 930))
    return n


def body_mm(pdf: Path) -> float:
    """Where the last line of text ends on the sheet, in mm."""
    t = subprocess.run(["pdftotext", "-bbox", str(pdf), "-"], check=True, capture_output=True, text=True).stdout
    return max(float(y) for y in re.findall(r'<word [^>]*yMax="([\d.]+)"', t)) * 25.4 / 72


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arena", type=Path, default=fig_arena.DATA)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    out = (a.out or OUT).resolve()
    check_arena(a.arena, a.out is None or out.is_relative_to(HERE) or a.arena.resolve().is_relative_to(HERE))
    out.mkdir(parents=True, exist_ok=True)
    n = numbers()
    n.update(ryan_numbers())
    n.update(arena_tokens(a.arena, out / "figs" if a.out else HERE / "figs" / "out"))
    fig_bcard.draw(n, out / "figs" if a.out else HERE / "figs" / "out")
    (out / "numbers.json").write_text(json.dumps(n, indent=1, sort_keys=True))
    src = (HERE / "poster.src.html").read_text()
    missing = sorted({k for k in re.findall(r"\{\{(\w+)\}\}", src) if k not in n})
    if missing:
        sys.exit(f"build: numbers not defined: {missing}")
    html = re.sub(r"\{\{(\w+)\}\}", lambda m: n[m.group(1)], src)
    html = html.replace("<head>", f'<head><base href="{HERE.as_uri()}/">')  # assets/ relative to the source
    page = out / "poster.html"
    page.write_text(html)
    pdf = out / "poster.pdf"
    subprocess.run(
        ["google-chrome", "--headless=new", "--no-sandbox", "--disable-gpu", "--no-pdf-header-footer",
         f"--print-to-pdf={pdf}", page.as_uri()],
        check=True, capture_output=True,
    )
    info = subprocess.run(["pdfinfo", str(pdf)], check=True, capture_output=True, text=True).stdout
    pages = int(re.search(r"Pages:\s+(\d+)", info).group(1))
    size = re.search(r"Page size:\s+([\d.]+) x ([\d.]+)", info)
    w, h = float(size.group(1)), float(size.group(2))
    print(f"pages {pages}, size {w:.0f} x {h:.0f} pt (A0 is 2384 x 3370); last text line ends at {body_mm(pdf):.0f} of 1189 mm")
    subprocess.run(["pdftoppm", "-png", "-r", "20", "-f", "1", "-l", "1", str(pdf), str(out / "preview")], check=True)
    if pages != 1 or abs(w - 2384) > 2 or abs(h - 3370) > 2:
        sys.exit("build: FAILED the page check (content overflows the sheet or the size is wrong)")


if __name__ == "__main__":
    main()
