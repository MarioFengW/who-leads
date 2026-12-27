"""Arena report for the team (Traditional Chinese), every result number read from the poster's arena files.

usage: python make_report.py POSTER_DIR PREDICTIONS_JSON OUT_DIR
Writes OUT_DIR/report.html and prints the Chrome command's result. Numbers typed by hand are only those
quoted from the arena session's mail (keep with `easy` in training) and are marked as such in the text.
"""
import json
import subprocess
import sys
from pathlib import Path

POSTER, PRED, OUT = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
S = json.loads((POSTER / "data/arena/arena_stats.json").read_text())
M = json.loads((POSTER / "data/arena/arena_meta.json").read_text())
P = json.loads(PRED.read_text())
FIGS = (POSTER / "figs/out").resolve().as_uri()
T = ["T1", "T4", "T8"]
A, B, C, D = "A Ryan final", "B Lucas final", "C Ryan only-led", "D Lucas self-play"
DES = {A: "A", B: "B", C: "C", D: "D"}
FAM = {A: "A（Ryan 最終版）", B: "B（Lucas 最終版）", C: "C（Ryan 對照組）", D: "D（Lucas 對照組）", "Ryan script": "Ryan 的腳本",
       "Lucas script": "Lucas 的腳本", "Lucas practice robot": "Lucas 的練習用機器人", "Lucas held-out robot": "Lucas 的 held-out 機器人"}
WHY = {"": "沒見過", "met in training": "訓練時見過", "same design": "同一設計", "same root": "同一起點"}
END = {"collision": "撞到障礙物", "timeout": "超時", "detach": "桿子被扯掉"}

r = lambda v: "–" if v is None else str(round(v))
pm = lambda e: f"{r(e['mean'])} <small>±{r(e['sd'])}</small>" if e.get("sd") is not None else r(e["mean"])
ci = lambda c: "–" if not c else f"[{r(c[0])}, {r(c[1])}]"
t3 = lambda f: " / ".join(r(f(t)) for t in T)
pair = lambda t, x, y: S["pairs"][t][f"{x} | {y}"]
sg = lambda v: f"{round(v):+d}".replace("-", "−")


def table(head, rows, cls=""):
    h = "".join(f"<th>{c}</th>" for c in head)
    b = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in row) + "</tr>" for row in rows)
    return f'<table class="{cls}"><thead><tr>{h}</tr></thead><tbody>{b}</tbody></table>'


def both_runs(e):
    """C has two runs: both values, no interval."""
    return " / ".join(r(v) for v in sorted(e["runs"].values())) if len(e["runs"]) == 2 else pm(e)


# ---------- 1. what was played
n_rows = sum(len(M["groups"][g]) for g in (A, B, C, D))
n_cols = sum(len(v) for v in M["groups"].values())
src = S["source"]

# ---------- 2. the two designs meet
meet_rows = []
for x, y, name in ((A, A, "A 配 A（不同訓練 run）"), (A, B, "<b>A 配 B（第一次見面）</b>"), (B, B, "B 配 B（同一起點，不算 zero-shot）")):
    for t in T:
        p = pair(t, x, y)
        meet_rows.append([name if t == "T1" else "", t[1:] + " 個障礙物", pm(p), f"{r(p['pair_low'])} – {r(p['pair_high'])}", ci(p["ci95"]), f"{p['trips']:,}"])
own = lambda t, x, y: pair(t, x, y)["of_partner_own"]

# ---------- 3. scores
score_rows = []
for g in (A, B, C, D):
    sc = S["scores"]["all"][g]
    score_rows.append([FAM[g], both_runs(sc["stranger"]), ci(sc["stranger"]["ci95"]), t3(lambda t: S["scores"][t][g]["stranger"]["mean"]),
                       f"<b>{both_runs(sc['panel'])}</b>", ci(sc["panel"]["ci95"]), t3(lambda t: S["scores"][t][g]["panel"]["mean"]),
                       f"{both_runs(sc['worst'])}（{FAM[sc['worst']['family']]}）", r(sc["range"])])
diff_rows = []
for k, name in ((f"{A} - {B}", "A − B"), (f"{A} - {C}", "A − C（A 的方法對上它的對照組）"), (f"{B} - {D}", "B − D（B 的方法對上它的對照組）")):
    d = lambda t: S["compare"][t][k]["panel"]
    diff_rows.append([name, f"<b>{sg(d('all')['diff'])}</b> {ci(d('all')['ci95'])}"] + [f"{sg(d(t)['diff'])} {ci(d(t)['ci95'])}" for t in T])
fam_rows = []
for g in (A, B, C, D):
    for i, (f, e) in enumerate(S["families"]["all"][g].items()):
        fam_rows.append([FAM[g] if i == 0 else "", FAM[f], both_runs(e), t3(lambda t: S["families"][t][g][f]["mean"])])

# ---------- 4. skill or teamwork
team_rows = []
for x, y, name in ((A, B, "<b>A 配 B</b>"), (A, A, "A 配 A"), (B, B, "B 配 B"), (A, D, "A 配 D"), (B, D, "B 配 D（同一起點）")):
    for t in T:
        p = pair(t, x, y)
        w, fe = p["teamwork"], p["failed_ended"]
        team_rows.append([name if t == "T1" else "", t[1:], f"{w['trips']:,} / {w['of_trips']:,}", f"<b>{r(w['fail'])}%</b> {ci(w['ci95'])}", f"{r(100 - p['mean'])}%",
                          "、".join(f"{END[k]} {r(v)}%" for k, v in sorted(fe.items(), key=lambda kv: -kv[1]))])

# ---------- 5. whose way
way_rows = []
for g in (A, B, C, D):
    w = lambda t: S["whose_way"][t]["R_insists"][g]
    way_rows.append([FAM[g] + ("（訓練時練過這個腳本）" if w("T1")["why_not"] else ""), t3(lambda t: w(t)["followed"]["mean"]), t3(lambda t: w(t)["success"]["mean"]),
                     " / ".join(str(w(t)["n_choice"]) for t in T)])
sw_rows = []
for scr, name in (("R_switch_A", "先被動、中途堅持、再被動（R_switch_A）"), ("R_switch_B", "先堅持、中途被動、再堅持（R_switch_B）")):
    for g in (A, B, D):
        w = lambda t: S["whose_way"][t][scr][g]
        sw_rows.append([name if g == A else "", DES[g], t3(lambda t: w(t)["followed"]["mean"]), t3(lambda t: w(t)["success"]["mean"])])
n_choice = " / ".join(str(S["whose_way"][t]["R_insists"][A]["scenes"]) for t in T)

# ---------- 6. per partner
prof = {g: {} for g in (A, B, C, D)}
for t in T:
    for g in prof:
        for e in S["profile"][t][g]:
            prof[g].setdefault(e["partner"], {"group": e["group"], "why": e["why_not"]})[t] = e["mean"]
partners = [p for grp in M["groups"].values() for p in grp]
prof_rows = []
for p in partners:
    row = [f"<code>{p}</code>"]
    for g in (A, B, C, D):
        e = prof[g].get(p)
        if not e:
            row.append("（自己的 run，見第 2 節）" if False else "–")
            continue
        vals = " / ".join(r(e.get(t)) for t in T)
        row.append(vals if e["why"] == "" else f'<span class="met">{vals} <small>（{WHY[e["why"]]}）</small></span>')
    prof_rows.append(row)
weak = {}
for g in prof:
    never = [(sum(e[t] for t in T if t in e) / sum(t in e for t in T), p) for p, e in prof[g].items() if e["why"] == ""]
    weak[g] = "、".join(f"<code>{p}</code>（{r(v)}）" for v, p in sorted(never)[:3])
    weak[g + "hi"] = "、".join(f"<code>{p}</code>（{r(v)}）" for v, p in sorted(never, reverse=True)[:3])

# ---------- 7. other observations
keep_runs = {k: [] for k in M["groups"][B]}
for name, v in pair("T1", B, D)["run_pairs"].items():
    keep_runs[name.split()[0]].append(v)
keep_txt = "、".join(f"{k} {r(sum(v) / len(v))}%" for k, v in keep_runs.items())
sec = lambda e, fmt: "–" if not e or e.get("median_s") is None else format(e["median_s"], fmt).replace("-", "−")
tm = lambda g, k, fmt=".1f": " / ".join(sec(S["time"][t][g].get(k), fmt) for t in T)
time_rows = [[FAM[g], tm(g, "strangers"), tm(g, "own copy"), tm(g, "same_scene_diff", "+.1f")] for g in (A, B, C, D)]
cc = pair("T1", C, C)
heldB = t3(lambda t: S["families"][t][B]["Lucas held-out robot"]["mean"])
easyB = " / ".join(r(prof[B]["L_easy"][t]) for t in T)

# ---------- 9. predictions
ended = lambda t, g, p: S["scripts_and_others_ended"][t][f"{g} | {p}"]
allsc = lambda t, g, p: 100 * ended(t, g, p).get("success", 0) / sum(ended(t, g, p).values())
actual = {
    "A x B (the two final designs meet)": lambda t: pair(t, A, B)["mean"], "A x A (different runs)": lambda t: pair(t, A, A)["mean"],
    "B x B (different runs, same root)": lambda t: pair(t, B, B)["mean"], "A x D": lambda t: pair(t, A, D)["mean"], "B x C": lambda t: pair(t, B, C)["mean"],
    "B with R_leads": lambda t: prof[B]["R_leads"][t], "B with R_passive": lambda t: prof[B]["R_passive"][t], "B with R_follows": lambda t: prof[B]["R_follows"][t],
    "B with R_insists (all scenes)": lambda t: allsc(t, B, "R_insists"), "A with L_easy": lambda t: prof[A]["L_easy"][t], "A with L_firm": lambda t: prof[A]["L_firm"][t],
    "A with Lucas held-out robots": lambda t: S["families"][t][A]["Lucas held-out robot"]["mean"],
    "B with Lucas held-out robots": lambda t: S["families"][t][B]["Lucas held-out robot"]["mean"],
}
assert set(actual) == set(P["predictions"]), set(actual) ^ set(P["predictions"])
pred_rows, err = [], []
for k, v in P["predictions"].items():
    pred_rows.append([k, " / ".join(str(v[t]) for t in T), t3(actual[k]), " / ".join(sg(actual[k](t) - v[t]) for t in T)])
    err += [abs(actual[k](t) - v[t]) for t in T]
dirs = [
    (P["directional"][0], pair("T4", B, A)["mean"] - pair("T4", D, A)["mean"] >= 10, f"4 個障礙物：B 配 A {r(pair('T4', B, A)['mean'])}，D 配 A {r(pair('T4', D, A)['mean'])}"),
    (P["directional"][1], all(pair(t, A, B)["mean"] > pair(t, C, B)["mean"] for t in T), f"A 配 B {t3(lambda t: pair(t, A, B)['mean'])}，C 配 B {t3(lambda t: pair(t, C, B)['mean'])}"),
    (P["directional"][2], pair("T1", B, A)["mean"] > S["families"]["T1"][B]["Lucas held-out robot"]["mean"],
     f"1 個障礙物：配 A {r(pair('T1', B, A)['mean'])}，配 held-out {r(S['families']['T1'][B]['Lucas held-out robot']['mean'])}"),
    (P["directional"][3], all(pair("T8", x, y)["mean"] < 30 for x in (A, B, C, D) for y in (A, B, C, D) if x != y),
     "8 個障礙物：" + "、".join(f"{DES[x]}{DES[y]} {r(pair('T8', x, y)['mean'])}" for x, y in ((A, B), (A, C), (A, D), (B, C), (C, D), (B, D)))),
]
assert len(P["directional"]) == 4
dir_rows = [[d, "<b>對</b>" if ok else "<b>錯</b>", why] for d, ok, why in dirs]

# ---------- appendix: 4 x 4 per task
grid = ""
for t in T:
    rows = [[FAM[x]] + [("<i>" if pair(t, x, y)["why_not"] else "") + pm(pair(t, x, y)) + ("</i>" if pair(t, x, y)["why_not"] else "") for y in (A, B, C, D)] for x in (A, B, C, D)]
    grid += f"<h4>{t[1:]} 個障礙物</h4>" + table(["列 ＼ 夥伴", "A", "B", "C", "D"], rows, "num")

AB, AA, BB = (lambda t: pair(t, A, B)["mean"]), (lambda t: pair(t, A, A)["mean"]), (lambda t: pair(t, B, B)["mean"])
pan = lambda g: both_runs(S["scores"]["all"][g]["panel"]).split(" <")[0]
dAB, dAC, dBD = (S["compare"]["all"][f"{x} - {y}"]["panel"] for x, y in ((A, B), (A, C), (B, D)))
teamAB = [pair(t, A, B)["teamwork"]["fail"] for t in T]
wayf = lambda g: t3(lambda t: S["whose_way"][t]["R_insists"][g]["followed"]["mean"])

HTML = f"""<!doctype html><html lang="zh-Hant"><head><meta charset="utf-8"><title>Arena 結果與結論</title><style>
@page {{ size: A4; margin: 16mm 15mm 16mm 15mm; }}
body {{ font-family: "Noto Sans CJK TC", "Noto Sans TC", sans-serif; font-size: 10.2pt; line-height: 1.55; color: #1a2233; }}
h1 {{ font-size: 21pt; margin: 0 0 1mm 0; color: #14305c; }} .sub {{ color: #56607a; margin-bottom: 4mm; }}
h2 {{ font-size: 14pt; color: #14305c; border-top: 1.6pt solid #14305c; padding-top: 2mm; margin: 7mm 0 2mm 0; break-after: avoid; }}
h3 {{ font-size: 11.2pt; margin: 4mm 0 1mm 0; break-after: avoid; }} h4 {{ font-size: 10pt; margin: 3mm 0 1mm 0; break-after: avoid; }}
p {{ margin: 1.2mm 0; }} ul, ol {{ margin: 1mm 0 1mm 0; padding-left: 6mm; }} li {{ margin: 0.6mm 0; }}
table {{ border-collapse: collapse; width: 100%; margin: 2mm 0 3mm 0; font-size: 9.1pt; }} tr {{ break-inside: avoid; }} thead {{ display: table-header-group; }}
th {{ background: #e8eef8; text-align: left; padding: 1.2mm 1.6mm; border-bottom: 1pt solid #14305c; font-weight: 600; }}
td {{ padding: 1mm 1.6mm; border-bottom: 0.4pt solid #cfd6e4; vertical-align: top; }}
td small, .met small {{ color: #6a7389; }} .met {{ color: #8a5a00; }} code {{ font-family: "DejaVu Sans Mono", monospace; font-size: 8.6pt; }}
.box {{ background: #f2f6fc; border-left: 3pt solid #2f6fd0; padding: 2.5mm 4mm; margin: 3mm 0; break-inside: avoid; }}
.warn {{ background: #fff7e6; border-left-color: #d98a00; }}
img {{ display: block; margin: 2mm auto; break-inside: avoid; }} .cap {{ font-size: 8.6pt; color: #56607a; margin-top: 0; }}
.pb {{ break-before: page; }}
</style></head><body>

<h1>Arena 結果與結論</h1>
<div class="sub">Who Leads?（RPL 2026 第 8 組）｜2026-12-27，結果打開後整理｜給 Lucas、Mario、Ryan、Sean</div>

<div class="box"><b>先講結論</b>
<ol>
<li><b>兩個分開做的設計，第一次見面就能一起搬。</b>A（Ryan 最終版）配 B（Lucas 最終版）的成功率是 <b>{t3(AB)}%</b>（1 / 4 / 8 個障礙物）。對照：A 配 A 是 {t3(AA)}%，B 配 B 是 {t3(BB)}%。</li>
<li><b>兩邊的方法都贏過自己的對照組。</b>用同一批誰都沒見過的夥伴來比（三種難度平均）：A {pan(A)}%、B {pan(B)}%，對照組 C {pan(C)}%、D {pan(D)}%。
差距：A − C 是 {sg(dAC['diff'])} {ci(dAC['ci95'])}，B − D 是 {sg(dBD['diff'])} {ci(dBD['ci95'])}。</li>
<li><b>在同一批夥伴上，A 比 B 高 {r(dAB['diff'])} 分</b> {ci(dAB['ci95'])}。這批夥伴是 Lucas 這邊的腳本和機器人，A 沒有主場優勢。</li>
<li><b>配合問題還沒解決。</b>在「兩隻各自配自己的複本都能過」的場景，A 配 B 仍有 {r(min(teamAB))}% 到 {r(max(teamAB))}% 失敗。</li>
<li><b>誰跟誰的路。</b>遇到堅持走某一邊的夥伴，A 有 {wayf(A)}% 走對方那一邊（A 訓練時練過這個腳本）；B 是 {wayf(B)}%，和它的對照組 D（{wayf(D)}%）差不多。</li>
<li><b>每個設計都有罩門，不能只看一個平均。</b>每個設計最差的那一類夥伴，成功率都在 {r(max(v['worst']['mean'] for v in S['scores']['all'].values()))}% 以下。</li>
</ol></div>

<h2>1. 這次跑了什麼</h2>
<ul>
<li><b>被測的機器人 {n_rows} 隻</b>，分四個設計：
  <b>A</b> = Ryan 最終版 P5H（兩種角色都學），{len(M['groups'][A])} 個訓練 run；
  <b>B</b> = Lucas 最終版 keep（跟多種夥伴練），{len(M['groups'][B])} 個；
  <b>C</b> = Ryan 的對照組 B640x4（訓練時夥伴只會跟，所以它只帶過頭），{len(M['groups'][C])} 個；
  <b>D</b> = Lucas 的對照組 PL_B（只跟自己的複本練），{len(M['groups'][D])} 個。</li>
<li><b>夥伴 {n_cols} 種</b>：上面 {n_rows} 隻機器人，加上 Ryan 的 {len(M['groups']['Ryan script'])} 個腳本、Lucas 的 {len(M['groups']['Lucas script'])} 個腳本、
Lucas 的 {len(M['groups']['Lucas practice robot'])} 隻練習用機器人和 {len(M['groups']['Lucas held-out robot'])} 隻 held-out 機器人。</li>
<li><b>規模</b>：場景種子 key {src['key']}（只跑這一次），每種難度 {src['scenes_per_task']} 個新場景，桿子兩端都坐一次；共 {src['cells']} 格、{src['trips']:,} 趟。
程式版本是 <code>crasni/arena</code> 的 <code>{src['commit'][:7]}</code>。</li>
<li><b>「沒見過」的定義</b>：夥伴不在這個設計的訓練名單裡、不是同一個設計的其他 run、也不是從同一個起點模型長出來的。只有「沒見過」的格子才算 zero-shot。
B 和 D 都從同一個起點模型（s30）接著練，所以 B 配 B、B 配 D、D 配 D 都不算 zero-shot，只當參考。</li>
<li><b>怎麼讀結果是事先寫好的</b>：指標、誤差的算法都在開跑前寫進 <code>poster/ARENA_METRICS.md</code>；「夥伴堅持哪一邊、有沒有走他那邊」的算法寫在 arena 的 README。打開結果之後才加的東西，本文都會標明。</li>
<li><b>數字的寫法</b>：表格裡是「平均 ± 標準差」，標準差是對該設計的幾個訓練 run 算的；方括號是 95% 區間（bootstrap 4000 次，訓練 run、夥伴、場景一起重抽）。
C 只有兩個 run，所以兩個值都列出來，不給區間。全文不做顯著性檢定。</li>
</ul>

<h2>2. 結論一：兩個設計第一次見面就能一起搬</h2>
{table(["配對", "難度", "成功率 %", "16 組 run 配對的最低 – 最高", "95% 區間", "趟數"], meet_rows, "num")}
<img src="{FIGS}/stranger.svg" style="width:118mm">
<p class="cap">每個點是一組訓練 run 的配對；色帶是 95% 區間。</p>
<ul>
<li>1 個障礙物時，A 配 B（{r(AB('T1'))}%）和各自配自己人（{r(AA('T1'))}%、{r(BB('T1'))}%）幾乎一樣。</li>
<li>難度越高，A 配 B 掉得越多，但 8 個障礙物時仍有 {r(AB('T8'))}%，比 B 配 B（{r(BB('T8'))}%）高，比 A 配 A（{r(AA('T8'))}%）低。也就是說：障礙物多的時候，B 跟 A 搭檔比跟自己人搭檔還好。</li>
<li>拿夥伴自己的水準當基準：A 配 B 的成功率是「B 配自己複本」的 {t3(lambda t: own(t, A, B))}%，是「A 配自己複本」的 {t3(lambda t: own(t, B, A))}%。
8 個障礙物時 B 配自己的複本只有 {r(pair('T8', A, B)['partner_own_copy'])}%，A 配自己的複本是 {r(pair('T8', B, A)['partner_own_copy'])}%：高難度時 A 配 B 掉下來，有一大部分是 B 自己在這個難度本來就弱；配合本身損失多少見第 4 節。</li>
<li>16 組 run 配對裡最低的一組是 {t3(lambda t: pair(t, A, B)['pair_low'])}%，沒有哪一組特別崩，所以可以說「這兩個設計能合作」，不只是「某幾組剛好合」。</li>
</ul>

<h2>3. 結論二、三：用同一批沒見過的夥伴比</h2>
<p>三個分數，都是三種難度的平均（後面附各難度）：</p>
<ul>
<li><b>陌生人分數</b>：這個設計所有「沒見過」的夥伴類別，各類成功率的平均（每一類權重相同）。每個設計沒見過的類別不一樣，所以這個分數不能直接互比。</li>
<li><b>共同夥伴</b>：四個設計都沒見過、也跟誰都不同起點的夥伴：Lucas 的腳本 <code>L_firm</code> 加四隻 held-out 機器人。<b>這是唯一可以拿來互比四個設計的分數。</b></li>
<li><b>最差類別</b>：沒見過的類別裡成功率最低的那一類。</li>
</ul>
{table(["設計", "陌生人分數", "95% 區間", "1 / 4 / 8", "共同夥伴", "95% 區間", "1 / 4 / 8", "最差類別", "最好 − 最差"], score_rows, "num")}
<h3>共同夥伴上的差距（同一批重抽算出的差值區間）</h3>
{table(["比較", "三種難度平均", "1 個障礙物", "4 個", "8 個"], diff_rows, "num")}
<ul>
<li><b>兩邊的方法都有效</b>：A 比它的對照組 C 高 {r(dAC['diff'])} 分，B 比它的對照組 D 高 {r(dBD['diff'])} 分，區間都不含 0。</li>
<li><b>A 比 B 高 {r(dAB['diff'])} 分</b>，三種難度平均的區間 {ci(dAB['ci95'])} 不含 0；分開看，4 個障礙物的區間 {ci(S['compare']['T4'][f'{A} - {B}']['panel']['ci95'])} 含 0。
<span style="color:#8a5a00">「A − B」這一項是打開結果之後才加進統計程式的</span>；事先寫好的是「用共同夥伴來互比四個設計」，區間的算法也是事先定的。</li>
<li>難度越高，差距越小：8 個障礙物時大家都低。</li>
</ul>
<h3>每個設計對每一類沒見過的夥伴</h3>
{table(["設計", "夥伴類別（只算沒見過的成員）", "三種難度平均 %", "1 / 4 / 8"], fam_rows, "num")}

<h2>4. 結論四：是技術問題還是配合問題</h2>
<p>做法：只看「兩隻機器人各自配自己的複本都能成功」的場景。在這些場景裡，混搭之後還失敗，就算成<b>配合失敗</b>；其他失敗可能只是技術不夠（單純過不了那個場景）。這是事先列好的描述性分析。</p>
{table(["配對", "難度", "兩邊都會的趟數 / 全部", "其中混搭失敗", "全部趟數的失敗率", "失敗是怎麼結束的（占全部失敗）"], team_rows, "num")}
<img src="{FIGS}/teamwork.svg" style="width:118mm">
<ul>
<li>A 配 B 的配合失敗是 {t3(lambda t: pair(t, A, B)['teamwork']['fail'])}%，和 A 配 A（{t3(lambda t: pair(t, A, A)['teamwork']['fail'])}%）同一個量級，比 B 配 B（{t3(lambda t: pair(t, B, B)['teamwork']['fail'])}%）高。</li>
<li>A 配 B 失敗時最常見的是撞到障礙物，其次是超時；桿子被扯掉（兩邊都硬要帶）最少。</li>
<li>B 配 D 的配合失敗特別高（1 個障礙物 {r(pair('T1', B, D)['teamwork']['fail'])}%），1 個障礙物時失敗大多是超時，見第 7 節。</li>
</ul>

<h2>5. 結論五：誰跟誰的路</h2>
<p>Ryan 的腳本 <code>R_insists</code> 會堅持走比較長的那一邊。只算「真的有左右可選」的場景（三種難度各 {n_choice} 個，共 64 個裡），看這一對最後有沒有每個決策點都走腳本那一邊。</p>
{table(["設計", "走對方那一邊的比例 %（1 / 4 / 8）", "成功率 %（1 / 4 / 8）", "趟數（1 / 4 / 8）"], way_rows, "num")}
<img src="{FIGS}/way.svg" style="width:118mm">
<ul>
<li>A 大多會走對方那一邊，而且走了幾乎都成功。要注意 A 訓練時就練過這個腳本，所以這一列不是 zero-shot。</li>
<li>B 大約一半的時候走對方那一邊（8 個障礙物降到 {r(S['whose_way']['T8']['R_insists'][B]['followed']['mean'])}%），和它的對照組 D 差不多，D 還略高一點。
也就是說：<b>B 比 D 好的地方，不是「更常走對方的路」</b>。</li>
<li>C 幾乎從不走對方那一邊（它只會帶頭），配這個腳本成功率是 0。</li>
</ul>
<p>另外兩個「中途換角色」的腳本（同樣只算有選擇的場景）：</p>
{table(["腳本", "設計", "走對方那一邊 %（1 / 4 / 8）", "成功率 %（1 / 4 / 8）"], sw_rows, "num")}

<h2>6. 結論六：每個設計的罩門（逐一夥伴）</h2>
<p>每個設計「沒見過」的夥伴裡，最差和最好的三個（括號內是各難度成功率的平均）：</p>
<ul>
<li><b>A</b>　最差：{weak[A]}；最好：{weak[A + 'hi']}</li>
<li><b>B</b>　最差：{weak[B]}；最好：{weak[B + 'hi']}</li>
<li><b>C</b>　最差：{weak[C]}；最好：{weak[C + 'hi']}</li>
<li><b>D</b>　最差：{weak[D]}；最好：{weak[D + 'hi']}</li>
</ul>
<ul>
<li><b>純跟隨的腳本 <code>L_easy</code>（自己完全不出力，只跟著桿子走）</b>是 A、B、D 共同的罩門：成功率 {t3(lambda t: prof[A]['L_easy'][t])}%（A）、{easyB}%（B）、{t3(lambda t: prof[D]['L_easy'][t])}%（D）。只有只會帶頭的 C 配它還行（{t3(lambda t: prof[C]['L_easy'][t])}%）。</li>
<li><b>B 配 Ryan 的腳本整體偏低</b>（這一類平均 {r(S['families']['all'][B]['Ryan script']['mean'])}%），尤其是會跟的那幾個（<code>R_follows</code> {t3(lambda t: prof[B]['R_follows'][t])}%）。</li>
<li><b>B 最合的夥伴反而是 A</b>：四隻 A 都排在 B 的夥伴名單最前面。</li>
<li>完整的逐一夥伴表在附錄 B。</li>
</ul>
<img src="{FIGS}/arena_strip_all.svg" style="width:178mm">
<p class="cap">海報上的下半張表：四個設計對十類其他夥伴（三種難度平均），右邊是三個分數。粗框 = 訓練時見過。</p>

<h2>7. 其他觀察和查證</h2>
<ul>
<li><b>C 配 C 是 0%</b>：{cc['trips']} 趟（1 個障礙物）全部是桿子被扯掉，4 和 8 個障礙物也一樣。兩隻都只會帶頭，正好是海報開頭「兩邊都帶」那個情況。</li>
<li><b>B 配 D 很看是哪一個 keep run</b>：1 個障礙物時，各 keep run 配四隻 D 的平均是 {keep_txt}；16 組配對從 {r(pair('T1', B, D)['pair_low'])}% 到 {r(pair('T1', B, D)['pair_high'])}%。1 個障礙物時失敗多半是超時。這一格是同一起點，本來就不算 zero-shot，海報上只當參考。</li>
<li><b>B 配 <code>L_easy</code> 的低分查證過了</b>：B 訓練時有 2 / 16 的房間是跟這個腳本練，arena 卻只有 {easyB}%。
回頭讀 keep 四個 run 的訓練紀錄，訓練最後 1000 萬步配這個腳本的成功率是 17.0 / 9.6 / 3.3%（類似考試的場景配置；這三個數字引自訓練紀錄，不是 arena 算的），腳本也是同一份程式。
所以低分是真的：「訓練時見過」不等於「學會了」。</li>
<li><b>和 Lucas 原本的驗證一致</b>：B 配 held-out 機器人在 arena 是 {heldB}%，原本驗證用的種子上是 51 / 37 / 18%。換一批場景，數字幾乎一樣。</li>
<li><b>搬運時間</b>（成功的趟，中位數秒數）：配陌生人並沒有比較慢。</li>
</ul>
{table(["設計", "配陌生人（1 / 4 / 8）", "配自己的複本（1 / 4 / 8）", "同一場景：陌生人 − 複本（秒）"], time_rows, "num")}

<h2>8. 可信度和限制</h2>
<ul>
<li><b>執行正確性</b>：開跑前跑過 9 項檢查（arena 的結果和雙方各自的評測程式逐趟一致、中斷重跑結果相同、禁用的種子和封存的機器人會被拒絕等），全部通過；程式經過兩輪獨立審查。
實際在兩台實驗室機器上分工跑，其中 137 格（17,152 趟）故意兩台都跑，結果逐位元組相同。{src['cells']} 格全部完成，紀錄檔沒有任何錯誤。</li>
<li><b>只有一個種子、每種難度 64 個場景</b>。8 個障礙物有左右可選的場景只有 {S['whose_way']['T8']['R_insists'][A]['scenes']} 個，第 5 節那裡的數字樣本比較小。</li>
<li><b>這是額外的比較</b>，不在 Lucas 事先登記的實驗計畫裡；arena 的 8 個障礙物也不是那份計畫的測驗。Lucas 的測試集沒有被動到。</li>
<li><b>held-out 機器人是驗證用的機器人</b>（Lucas 選模型時用過），不是全新的測試夥伴。B 訓練時見過 <code>GB_g31</code>、<code>GP_all_s65</code> 和 <code>L_easy</code>；A 訓練時見過 Ryan 的六個腳本；C 見過 <code>R_follows</code> 和 <code>R_passive</code>。</li>
<li><b>共同夥伴偏 Lucas 這邊</b>（腳本和機器人都是 Lucas 的），這對 B 有利，A 仍然比較高。反過來沒有「Ryan 這邊、而且 A 也沒見過」的夥伴可以比。</li>
<li><b>區間可能略窄</b>：用模擬資料檢查時，95% 區間的實際涵蓋率是 92–95%。</li>
<li><b>打開結果後才加的</b>：只有「A − B 在共同夥伴上的差距」這一項（見第 3 節）。其他指標都是事先寫好的。</li>
</ul>

<h2>9. 我們（Lucas 這邊）事先的預測對照</h2>
<p>預測檔在開跑前鎖定（sha256 <code>0bcbb0de…bd87</code>），hash 已先交給 Ryan。Ryan 的預測檔（hash <code>d5313c02…9c9e</code>）還沒交換，拿到後再補上雙方對照。單位都是成功率 %，1 / 4 / 8 個障礙物。</p>
{table(["預測項目", "預測", "實際", "實際 − 預測"], pred_rows, "num")}
<p>39 個數字的平均絕對誤差是 {sum(err) / len(err):.1f} 分。最大的落差：A 配 B、A 配 D、B 配 C 都比預測高很多（我們低估了不同設計之間的合作），B 配 Ryan 會跟的腳本則比預測低很多。</p>
{table(["方向性預測（原文）", "結果", "實際數字"], dir_rows)}

<h2>10. 海報怎麼放，以及需要大家決定的事</h2>
<ul>
<li>海報草稿 v0.5 已經放進真實數據（一頁 A0，右上角仍標 DRAFT）。頂端橫幅加了 A 配 B 的 {r(AB('T1'))}% 和 {r(AB('T8'))}%；「What we learned」換成五條結論（對照組、第一次見面、配合、誰跟誰的路、逐一夥伴）。海報上的數字都由程式從結果檔帶入，沒有手打。</li>
<li><b>請 Ryan 看</b>：為了塞進一頁，原本的兩條（"Varied partners do the most"、"For A they are not enough"）被新的五條擠掉了；A 那一格的 25% / 25% 寫法和腳本名稱也請確認。</li>
<li><b>要決定</b>：海報要不要用文字寫出「A 在共同夥伴上高於 B」（目前只列數字 {pan(A)} 對 {pan(B)}）。</li>
<li><b>要決定</b>：arena 區塊有些字是 24–34 pt，低於助教說的 34–40 pt；QR code 要連到哪裡（團隊 repo 是 private）；印刷。</li>
<li><b>Mario、Sean</b>：你們兩個任務的長條圖沒有變動，數字請再看一眼。</li>
</ul>

<h2 class="pb">附錄 A：四個設計互相配對（成功率 % ± 訓練 run 的標準差）</h2>
<p>列是被測的設計，欄是夥伴。斜體 = 不算 zero-shot（同一設計或同一起點）。</p>
{grid}

<h2>附錄 B：逐一夥伴的成功率 %（1 / 4 / 8 個障礙物）</h2>
<p>每格是該設計各訓練 run 的平均。「–」= 該夥伴沒有跑這個難度（練習用和 held-out 機器人只跑它們自己配複本通過的難度）。
<span class="met">褐色</span> = 不算沒見過。同一設計的其他 run 不在這張表（見附錄 A），所以那幾格也是「–」。<code>R_insists</code> 只算有選擇的場景。</p>
{table(["夥伴", "A", "B", "C", "D"], prof_rows, "num")}

<p class="cap">資料來源：<code>poster/data/arena/</code> 的 arena.csv、arena_sides.csv、arena_stats.json（由 861 個逐趟紀錄檔算出）。本文所有結果數字由程式從這些檔案讀出；
第 7 節引自訓練紀錄的三個數字和原本驗證的三個數字除外。</p>
</body></html>"""

OUT.mkdir(parents=True, exist_ok=True)
(OUT / "report.html").write_text(HTML, encoding="utf-8")
pdf = OUT / "arena_conclusions_group8_1227.pdf"
subprocess.run(["google-chrome", "--headless=new", "--no-sandbox", "--disable-gpu", "--no-pdf-header-footer",
                f"--print-to-pdf={pdf}", (OUT / "report.html").resolve().as_uri()], check=True, capture_output=True)
print(pdf)
