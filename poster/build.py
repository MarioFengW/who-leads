"""Build the A0 poster: fill numbers into poster.src.html, print to PDF with headless Chrome,
check the result. Every number on the poster comes from data/pairs.csv through figs/agg.py or
from NUMBERS_FIXED below (results of teammates, each with its source).

    python poster/build.py            # writes poster/out/poster.html, .pdf, preview.png
"""

from __future__ import annotations

import json
import re
import statistics
import subprocess
import sys
from decimal import Decimal
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "figs"))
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
    v, k = by_family(rows, "b66", "T1", AUDIT, marks=("48",))["s64"]
    assert k == 4, k
    n["b66_fam_s64"] = f"{v:.0f}"
    for t in fam:
        for p, (v, _) in fam[t].items():
            n[f"{t}_fam_{p}"] = f"{v:.0f}"
    return n


# recipe, label, (earlier robots, scripted partners, own mirror, guess head, memory)
ABLATION = [
    ("PL_B", "Itself only (control)", (0, 0, 0, 0, 0)),
    ("nopool", "No earlier robots", (0, 1, 1, 1, 1)),
    ("plain", "Varied partners", (1, 1, 1, 0, 0)),
    ("nomem", "+ guess head", (1, 1, 1, 1, 0)),
    ("keep", "+ memory = ours", (1, 1, 1, 1, 1)),
]


def ablation(rows) -> tuple[str, str]:
    cells = {}
    for arm, _, _ in ABLATION:
        for task in ("T1", "T4", "T8"):
            v = list(per_seed(rows, arm, task, "partners").values())
            cells[arm, task] = (statistics.mean(v), statistics.stdev(v), len(v))
    out = []
    for arm, label, flags in ABLATION:
        tds = [f'<td class="name">{label}</td>']
        tds += ['<td class="ck">\u2713</td>' if f else '<td class="no">\u2013</td>' for f in flags]
        for task in ("T1", "T4", "T8"):
            full = sorted((cells[a, task][0] for a, _, _ in ABLATION if cells[a, task][2] >= 4), reverse=True)
            m, sd, k = cells[arm, task]
            cls = "" if k < 4 else "best" if m == full[0] else "second" if m == full[1] else ""
            tds.append(f'<td class="{cls}"><span class="v">{m:.1f}</span> <span class="sd">\u00b1{sd:.1f}</span></td>')
        out.append(f'      <tr class="{"ours" if arm == "keep" else ""}">' + "".join(tds) + "</tr>")
    runs = " and ".join(f"{v:.0f}%" for v in per_seed(rows, "nopool", "T1", "partners").values())
    return "\n".join(out), runs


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
    # the values Ryan's CONTEXT.md prints; a mismatch means the copy or the reading is wrong
    want = {"r_leads": "70", "r_follows": "75", "r_twice": "43", "r_twice_lo": "37", "r_twice_hi": "50",
            "r_led_leads": "47", "r_led_follows": "3", "r_led_twice": "9", "r_fol_leads": "0",
            "r_fol_follows": "71", "r_fol_twice": "0", "r_yields": "94", "r_yields_fake": "14",
            "r_var_leads": "1", "r_var_follows": "68", "r_both_leads": "60", "r_both_follows": "71"}
    bad = {k: (n[k], v) for k, v in want.items() if n[k] != v}
    assert not bad, bad
    return n


def main() -> None:
    OUT.mkdir(exist_ok=True)
    n = numbers()
    n.update(ryan_numbers())
    n["ablation_rows"], n["nopool_runs"] = ablation(load())
    (OUT / "numbers.json").write_text(json.dumps(n, indent=1, sort_keys=True))
    src = (HERE / "poster.src.html").read_text()
    missing = sorted({k for k in re.findall(r"\{\{(\w+)\}\}", src) if k not in n})
    if missing:
        sys.exit(f"build: numbers not defined: {missing}")
    html = re.sub(r"\{\{(\w+)\}\}", lambda m: n[m.group(1)], src)
    (HERE / "poster.html").write_text(html)  # next to assets/ and figs/ so relative paths work
    pdf = OUT / "poster.pdf"
    subprocess.run(
        ["google-chrome", "--headless=new", "--no-sandbox", "--disable-gpu", "--no-pdf-header-footer",
         f"--print-to-pdf={pdf}", (HERE / "poster.html").as_uri()],
        check=True, capture_output=True,
    )
    info = subprocess.run(["pdfinfo", str(pdf)], check=True, capture_output=True, text=True).stdout
    pages = int(re.search(r"Pages:\s+(\d+)", info).group(1))
    size = re.search(r"Page size:\s+([\d.]+) x ([\d.]+)", info)
    w, h = float(size.group(1)), float(size.group(2))
    print(f"pages {pages}, size {w:.0f} x {h:.0f} pt (A0 is 2384 x 3370)")
    subprocess.run(["pdftoppm", "-png", "-r", "20", "-f", "1", "-l", "1", str(pdf), str(OUT / "preview")], check=True)
    if pages != 1 or abs(w - 2384) > 2 or abs(h - 3370) > 2:
        sys.exit("build: FAILED the page check (content overflows the sheet or the size is wrong)")


if __name__ == "__main__":
    main()
