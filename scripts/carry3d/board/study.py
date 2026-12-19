"""Study page: one row per arm (all seeds side by side), success by partner type, trend, ETA and
the stranger-test bar. Pure page builder; collect.py hands it the board runs and writes study.html.

An arm is a run id without its seed suffix: V3_AD3_M1_s1 and V3_AD3_M1_s2 are arm V3_AD3_M1;
a continuation V3_AD_m5_s1c is arm V3_AD_m5 (cont). Plain-word labels, groups and baselines come
from studies.json next to this file; arms not listed there still show, under "Other".
"""

from __future__ import annotations

import html
import json
import re
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
CATS = ("all", "self", "self~m", "pool", "easy", "firm", "mild", "changer", "wrong")
CAT_NAME = {"all": "all partners", "self": "self", "self~m": "mirrored self", "pool": "practice robots",
            "easy": "easy (script)", "firm": "firm (script)", "mild": "mild (script)",
            "changer": "changer (script)", "wrong": "wrong (script)"}
SEED_COLORS = ("#257de0", "#f47230", "#00b894")  # validated default slots 1-3, fixed order
BASE_COLOR = "#8a8a8a"
WINDOW_M = 2  # "now" = the last 2M steps
TREND_GAP_M = 6  # trend = now vs the 2M window 6M earlier
_SEED = re.compile(r"^(.*)_s(\d+)(c?)$")


def category(key: str) -> str:
    """outcomes.jsonl by_kind key -> partner category. 'T1' self, 'T1~m' mirrored self,
    'T1@s11' / 'T1@s11~m' pool robot, 'T1@s:easy' scripted style."""
    if "@s:" in key:
        return key.split("@s:", 1)[1].removesuffix("~m")
    if "@" in key:
        return "pool"
    return "self~m" if key.endswith("~m") else "self"


def arm_of(run_id: str) -> tuple[str, str] | None:
    """(arm, seed label) or None when the id has no seed suffix."""
    m = _SEED.match(run_id)
    if not m:
        return None
    return (m.group(1) + (" (cont)" if m.group(3) else ""), "s" + m.group(2))


def window(by_cat: list, lo: float, hi: float) -> dict:
    """{cat: (episodes, successes)} summed over million bins lo <= M < hi."""
    out = {c: [0, 0] for c in CATS}
    for m, cats in by_cat:
        if lo <= m < hi:
            for c, (n, s) in cats.items():
                if c in out:
                    out[c][0] += n
                    out[c][1] += s
                out["all"][0] += n
                out["all"][1] += s
    return {c: tuple(v) for c, v in out.items()}


def rate(ns) -> float | None:
    n, s = ns
    return s / n if n >= 10 else None  # fewer than 10 trips: no number


def seed_summary(run: dict) -> dict:
    by_cat = run.get("by_cat") or []
    last = max((m for m, _ in by_cat), default=None)
    if last is None:
        return {"now": {}, "trend": None, "last_m": None}
    now = window(by_cat, last + 1 - WINDOW_M, last + 1)
    then = window(by_cat, last + 1 - WINDOW_M - TREND_GAP_M, last + 1 - TREND_GAP_M)
    a, b = rate(now["all"]), rate(then["all"])
    trend = (a - b) if (a is not None and b is not None and last + 1 - TREND_GAP_M >= WINDOW_M) else None
    return {"now": {c: rate(v) for c, v in now.items()}, "trend": trend, "last_m": last}


def curve(by_cat: list, cat: str, offset_m: float) -> list:
    """[(M, success)] in 2M bins."""
    if not by_cat:
        return []
    last = max(m for m, _ in by_cat)
    pts = []
    for lo in range(0, int(last) + 1, 2):
        r = rate(window(by_cat, lo, lo + 2)[cat])
        if r is not None:
            pts.append((lo + 1 + offset_m, r))
    return pts


def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def bar_check(now: dict, bar: dict) -> tuple[bool | None, list]:
    """Stranger-test bar on the seed mean. Returns (passed or None if no data, [(cat, need, have)])."""
    rows, ok = [], True
    for c, need in bar.items():
        have = now.get(c)
        rows.append((c, need, have))
        if have is None:
            return None, rows
        ok &= have >= need
    return ok, rows


def build_arms(runs: list, studies: dict) -> list:
    known = {a["arm"]: (g["title"], a) for g in studies.get("groups", []) for a in g.get("arms", [])}
    prefixes = tuple(studies.get("prefixes", []))
    arms: dict = {}
    for r in runs:
        rid = str(r.get("id") or "")
        got = arm_of(rid)
        if not got or not rid.startswith(prefixes) or r.get("kind") == "eval":
            continue
        name, seed = got
        arms.setdefault(name, []).append((seed, r))
    out = []
    for name, seeds in arms.items():
        seeds.sort(key=lambda x: int(x[0][1:]))
        group, spec = known.get(name, ("Other", {}))
        sums = [seed_summary(r) for _, r in seeds]
        now = {c: mean([s["now"].get(c) for s in sums]) for c in CATS}
        statuses = {r["status"] for _, r in seeds}
        out.append({"arm": name, "group": group, "label": spec.get("label") or
                    first_clause((seeds[0][1].get("note") or {}).get("title")),
                    "base": spec.get("base"), "offset_m": spec.get("offset_m", 0),
                    "seeds": seeds, "sums": sums, "now": now,
                    "trend": mean([s["trend"] for s in sums]),
                    "running": "running" in statuses,
                    "stopped": statuses <= {"stopped"}})
    return out


def first_clause(t: str | None) -> str:
    if not t:
        return ""
    return re.split(r"[.;:(]", t, maxsplit=1)[0][:110]


def verdict(arm: dict) -> tuple[str, str]:
    """(word, css class) in plain words."""
    a, t = arm["now"].get("all"), arm["trend"]
    if a is None:
        return ("waiting", "muted")
    if a < 0.05 and t is not None and t < -0.10:
        return ("collapsed", "bad")
    if t is None:
        return ("too early", "muted")
    if t >= 0.05:
        return ("rising", "good")
    if t <= -0.05:
        return ("falling", "bad")
    return ("flat", "warn")


# ---------- html ----------

def esc(x) -> str:
    return html.escape(str(x))


def pct(x) -> str:
    return "–" if x is None else f"{x * 100:.0f}"


def cell_bg(x) -> str:
    """Sequential single-hue (blue) fill by success; text stays in text ink."""
    if x is None:
        return ""
    steps = ("#ffffff", "#e6f0fc", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced")
    i = min(len(steps) - 1, int(x * 100) // 18)
    ink = "#ffffff" if i == len(steps) - 1 else "#191919"
    return f' style="background:{steps[i]};color:{ink}"'


def progress(seed: str, r: dict, offset_m: float, now_t: float) -> str:
    steps, budget = r.get("steps"), r.get("budget")
    st = r["status"]
    txt = f"{seed} "
    if steps is not None:
        txt += f"{steps / 1e6 + offset_m:.0f}M"
        if budget:
            txt += f"/{budget / 1e6 + offset_m:.0f}M"
    if st == "running" and r.get("eta"):
        txt += f" · done {datetime.fromtimestamp(r['eta']):%H:%M}"
    elif st == "planned":
        txt = f"{seed} queued"
    elif st != "running":
        txt += f" · {st}"
    host = r.get("host") or ""
    return f'<div class="seed" title="{esc(r.get("id"))} on {esc(host)}">{esc(txt)}</div>'


def svg_chart(series: list, base: list | None, title: str, w=210, h=110) -> str:
    """Small line chart, y 0-100%, x in M. series: [(label, color, pts)]."""
    allx = [x for _, _, p in series for x, _ in p] + [x for x, _ in (base or [])]
    if not allx:
        return f'<div class="mini"><div class="mt">{esc(title)}</div><div class="muted">no data</div></div>'
    x1 = max(allx)
    L, R, T, B = 26, 6, 6, 18
    sx = lambda x: L + (w - L - R) * x / max(x1, 1)
    sy = lambda y: T + (h - T - B) * (1 - y)
    g = []
    for yv in (0, 0.5, 1):
        g.append(f'<line x1="{L}" x2="{w - R}" y1="{sy(yv):.1f}" y2="{sy(yv):.1f}" class="grid"/>'
                 f'<text x="{L - 4}" y="{sy(yv) + 3:.1f}" class="ax" text-anchor="end">{int(yv * 100)}</text>')
    g.append(f'<text x="{w - R}" y="{h - 4}" class="ax" text-anchor="end">{x1:.0f}M</text>'
             f'<text x="{L}" y="{h - 4}" class="ax">0</text>')
    if base:
        d = " ".join(f"{sx(x):.1f},{sy(y):.1f}" for x, y in base)
        g.append(f'<polyline points="{d}" fill="none" stroke="{BASE_COLOR}" stroke-width="2" '
                 f'stroke-dasharray="4 3"/>')
    for label, color, pts in series:
        if not pts:
            continue
        d = " ".join(f"{sx(x):.1f},{sy(y):.1f}" for x, y in pts)
        g.append(f'<polyline points="{d}" fill="none" stroke="{color}" stroke-width="2"/>')
        for x, y in pts:  # hover targets bigger than the line
            g.append(f'<circle cx="{sx(x):.1f}" cy="{sy(y):.1f}" r="5" fill="transparent">'
                     f'<title>{esc(label)} at {x:.0f}M: {y * 100:.0f}%</title></circle>')
    return (f'<div class="mini"><div class="mt">{esc(title)}</div>'
            f'<svg width="{w}" height="{h}" role="img" aria-label="{esc(title)}">{"".join(g)}</svg></div>')


def arm_detail(arm: dict, by_name: dict) -> str:
    base = by_name.get(arm["base"]) if arm["base"] else None
    charts = []
    for c in CATS:
        series = [(f"{seed}", SEED_COLORS[i % 3], curve(r.get("by_cat") or [], c, arm["offset_m"]))
                  for i, (seed, r) in enumerate(arm["seeds"])]
        bpts = None
        if base:
            curves = [curve(r.get("by_cat") or [], c, base["offset_m"]) for _, r in base["seeds"]]
            xs = sorted({x for p in curves for x, _ in p})
            bpts = [(x, mean([dict(p).get(x) for p in curves])) for x in xs]
            bpts = [(x, y) for x, y in bpts if y is not None]
        charts.append(svg_chart(series, bpts, CAT_NAME[c]))
    legend = " ".join(f'<span class="key"><i style="background:{SEED_COLORS[i % 3]}"></i>{esc(s)}</span>'
                      for i, (s, _) in enumerate(arm["seeds"]))
    if base:
        legend += f' <span class="key"><i class="dash"></i>base: {esc(arm["base"])} (seed mean)</span>'
    ids = ", ".join(f'{esc(r.get("id"))} ({esc(r.get("host"))})' for _, r in arm["seeds"])
    return (f'<div class="detail"><div class="legend">{legend}</div>'
            f'<div class="grid9">{"".join(charts)}</div><div class="muted small">runs: {ids}. '
            f'Each point = success over 2M steps of training trips (≥10 trips).</div></div>')


def arm_row(arm: dict, bar: dict, by_name: dict, now_t: float) -> str:
    word, cls = verdict(arm)
    passed, rows = bar_check(arm["now"], bar)
    if passed is None:
        bar_txt = '<span class="muted">–</span>'
    else:
        miss = [f"{CAT_NAME[c].split(' (')[0]} {pct(h)}<{int(n * 100)}" for c, n, h in rows
                if h is not None and h < n]
        bar_txt = ('<span class="pill good">✓ ready</span>' if passed else
                   f'<span class="pill muted" title="{esc(", ".join(miss))}">✗ {len(miss)} short</span>')
    seeds = "".join(progress(s, r, arm["offset_m"], now_t) for s, r in arm["seeds"])
    t = arm["trend"]
    trend = "–" if t is None else f"{t * 100:+.0f}"
    cells = "".join(f'<td class="num"{cell_bg(arm["now"].get(c))} title="'
                    + esc(" / ".join(f"{s}: {pct(x['now'].get(c))}" for (s, _), x in zip(arm["seeds"], arm["sums"])))
                    + f'">{pct(arm["now"].get(c))}</td>' for c in CATS)
    return (f'<tbody class="arm"><tr onclick="this.parentNode.classList.toggle(\'open\')">'
            f'<td class="name"><b>{esc(arm["arm"])}</b><div class="lbl">{esc(arm["label"])}</div></td>'
            f'<td>{seeds}</td><td><span class="pill {cls}">{word}</span></td>'
            f'<td class="num">{trend}</td>{cells}<td>{bar_txt}</td></tr>'
            f'<tr class="more"><td colspan="{5 + len(CATS)}">{arm_detail(arm, by_name)}</td></tr></tbody>')


CSS = """
body{font:13px/1.4 system-ui,sans-serif;color:#191919;background:#fff;margin:16px 20px}
h1{font-size:18px;margin:0 0 4px} h2{font-size:15px;margin:22px 0 6px}
.muted{color:#666}.small{font-size:11px}
table{border-collapse:collapse;width:100%} th{font-weight:600;text-align:left;color:#666;
 font-size:11px;padding:4px 6px;border-bottom:1px solid #ddd;position:sticky;top:0;background:#fff}
td{padding:5px 6px;border-bottom:1px solid #eee;vertical-align:top}
td.num{text-align:right;font-variant-numeric:tabular-nums;width:46px}
tbody.arm>tr:first-child{cursor:pointer} tbody.arm>tr:first-child:hover td.name{background:#f4f8fe}
tr.more{display:none} tbody.open tr.more{display:table-row}
.name{min-width:230px}.lbl{color:#666;font-size:12px;max-width:340px}
.seed{white-space:nowrap;font-size:12px}
.pill{display:inline-block;padding:1px 7px;border-radius:9px;font-size:11px;white-space:nowrap}
.good{background:#dcf3e0;color:#0b5d1a}.bad{background:#fde2e2;color:#9b1c1c}
.warn{background:#fff1cc;color:#7a5200}.pill.muted{background:#f0f0f0}
.detail{padding:6px 0 10px}.grid9{display:flex;flex-wrap:wrap;gap:8px}
.mini{border:1px solid #eee;border-radius:6px;padding:4px}.mt{font-size:11px;color:#666}
.grid{stroke:#e8e8e8}.ax{font-size:9px;fill:#888}
.legend{margin-bottom:6px}.key{margin-right:14px;font-size:12px}
.key i{display:inline-block;width:14px;height:3px;vertical-align:middle;margin-right:5px}
.key i.dash{background:repeating-linear-gradient(90deg,#8a8a8a 0 4px,transparent 4px 7px)}
.help{background:#f7f7f7;border-radius:6px;padding:8px 12px;margin:8px 0 4px;max-width:1100px}
"""


def page(runs: list, studies: dict, now_t: float) -> str:
    arms = build_arms(runs, studies)
    by_name = {a["arm"]: a for a in arms}
    bar = studies.get("bar", {})
    order = [g["title"] for g in studies.get("groups", [])] + ["Other"]
    head = ("<tr><th>arm (click for curves)</th><th>seeds · progress</th><th>status</th>"
            "<th title='success now minus 6M earlier, points'>trend</th>"
            + "".join(f"<th class='num'>{esc(CAT_NAME[c].replace(' (script)', ''))}</th>" for c in CATS)
            + "<th>stranger-test bar</th></tr>")
    parts = []
    stopped = []
    for g in order:
        rows = [a for a in arms if a["group"] == g]
        # listed arms always show in their group (16M cuts are "stopped" on purpose);
        # unlisted arms whose seeds all stopped go to the bottom
        live = [a for a in rows if g != "Other" or not a["stopped"]]
        stopped += [a for a in rows if g == "Other" and a["stopped"]]
        if not live:
            continue
        live.sort(key=lambda a: (not a["running"], a["arm"]))
        parts.append(f"<h2>{esc(g)}</h2><table>{head}"
                     + "".join(arm_row(a, bar, by_name, now_t) for a in live) + "</table>")
    if stopped:
        stopped.sort(key=lambda a: a["arm"])
        parts.append(f"<details><summary><h2 style='display:inline'>Other stopped arms ({len(stopped)})"
                     "</h2></summary><table>" + head
                     + "".join(arm_row(a, bar, by_name, now_t) for a in stopped) + "</table></details>")
    bar_txt = ", ".join(f"{CAT_NAME[c].split(' (')[0]} ≥ {int(v * 100)}%" for c, v in bar.items())
    help_ = (f'<div class="help">Numbers are training success (%) over the last {WINDOW_M}M steps, '
             f'mean of the seeds (hover a cell for each seed). <b>trend</b> = that minus the same window '
             f'{TREND_GAP_M}M steps earlier: rising ≥ +5, falling ≤ −5. Columns are who the robot carried '
             f'with: itself, its mirrored self, the frozen practice robots, and the five scripted styles. '
             f'<b>Stranger-test bar</b>: {esc(bar_txt)} (seed mean). Click a row for curves '
             f'(dashed grey = its base arm).</div>')
    return (f"<!doctype html><meta charset=utf-8><title>who-leads study</title>"
            f"<meta http-equiv=refresh content=180><style>{CSS}</style>"
            f"<h1>who-leads: arms side by side</h1><div class=muted>updated "
            f"{datetime.fromtimestamp(now_t):%H:%M} · refreshes every 3 min · "
            f"<a href='/'>run board</a> · <a href='/study?open'>open all curves</a></div>"
            f"{help_}{''.join(parts)}"
            "<script>if(location.search.includes('open'))"
            "document.querySelectorAll('tbody.arm').forEach(t=>t.classList.add('open'))</script>")


def load_studies() -> dict:
    p = HERE / "studies.json"
    return json.loads(p.read_text()) if p.exists() else {"prefixes": [], "groups": []}
