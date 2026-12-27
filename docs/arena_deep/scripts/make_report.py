# Run: ~/agent-workbench/worktrees/who-leads/unified-env/.venv/bin/python ~/agent-workbench/scratch/who-leads/orch/arena_deep/report/make_report.py
"""Owner report (Traditional Chinese) of the arena deep analysis: report/arena_deep_report_1227.html and .pdf.

Every result number in the text and the tables is read here from ../tables (CSV and JSON written by the
numbered scripts in ../scripts); none is typed. Typed numbers are only the fixed rules of the environment
and of this analysis (0.25 m goal circle, 2 s, 0.05 m/s, 45 s, 0.5 m/s cap, the 1 m "arrived" radius, the
6 s "early" limit, the 0.3 cosine that defines the front end). Figures: report/figs (make_figs.py).
The PDF is printed by headless Chrome from the HTML."""
import csv
import json
import statistics
import subprocess
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
TAB = HERE.parent / "tables"
T3 = ("T1", "T4", "T8")


def rd(name):
    with open(TAB / f"{name}.csv", newline="") as f:
        return list(csv.DictReader(f))


def js(name):
    return json.loads((TAB / f"{name}.json").read_text())


def pick(rows, **kw):
    r = [x for x in rows if all(x[k] == v for k, v in kw.items())]
    assert len(r) == 1, (kw, len(r))
    return r[0]


def p0(v):
    return f"{100 * float(v):.0f}"


def p1(v):
    return f"{100 * float(v):.1f}"


def n(v):
    return f"{int(float(v)):,}"


def f1(v):
    return f"{float(v):.1f}"


def f2(v):
    return f"{float(v):.2f}"


def sg(v, d=1):
    v = round(float(v), d)
    return f"{v + 0.0:+.{d}f}".replace("-", "−") if v != 0 else f"{0:.{d}f}"


def t3(f, sep=" / "):
    return sep.join(str(f(t)) for t in T3)


def ci(lo, hi, scale=100.0, d=1):
    f = lambda v: f"{round(scale * float(v), d) + 0.0:.{d}f}".replace("-", "−")
    return "[" + f(lo) + ", " + f(hi) + "]"


def rng(vals, d=0):
    lo, hi = f"{min(vals):.{d}f}", f"{max(vals):.{d}f}"
    return lo if lo == hi else f"{lo}–{hi}"


def table(head, rows, cls=""):
    h = "".join(f"<th>{c}</th>" for c in head)
    b = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in row) + "</tr>" for row in rows)
    return f'<table class="{cls}"><thead><tr>{h}</tr></thead><tbody>{b}</tbody></table>'


def fig(name, cap, width="100%"):
    assert (HERE / "figs" / f"{name}.png").exists(), name
    return f'<div class="fig"><img src="figs/{name}.png" style="width:{width}"><p class="cap">{cap}</p></div>'


EX = '<span class="t ex">探索性：結果打開之後才想到要看的</span>'
PRE = '<span class="t pre">事先寫在 ARENA_METRICS.md 的描述項目</span>'
TW2 = '<span class="t ok">算過兩次，結果相同</span>'
TW3 = '<span class="t ok">算過兩次，orchestrator 另外用自己的程式再確認一次</span>'
ONCE = '<span class="t once">只算過一次</span>'


def tags(*t):
    return '<div class="tags">' + "".join(t) + "</div>"


def limits(text):
    return f'<div class="box warn"><b>這個結果沒有說明的事</b>　{text}</div>'


def src(text):
    return f'<p class="src">出處：{text}</p>'


# ------------------------------------------------------------------------------------------------ tables
C02, C03, C15, C16 = js("checks_02"), js("checks_03"), js("checks_15"), js("checks_16")
FM = [r for r in rd("front_rear_matrix") if r["which"] == "all"]
FP, FC, SE = rd("front_rear_paired"), rd("front_rear_classes"), rd("seat_effect")
FH, CW, CA = rd("front_hit_rates"), rd("collision_who"), rd("compare_arena_why")
TT, RS, TC = rd("timeout_totals"), rd("reach_vs_settle"), rd("timeout_classes")
BR, GP = rd("bd_by_run"), rd("bd_goal_phase")
DS, PO, EC = rd("detach_summary"), rd("pairing_outcomes"), rd("early_collisions")
SCF, SO, SCL = rd("sides_conflict"), rd("sides_shorter_own"), rd("sides_classes")
VS, SW, SP, SF, LB = rd("variance_split"), rd("seat_swap"), rd("scene_special"), rd("scene_feature_corr"), rd("logit_blocks")
PM, PME, TW, RO = rd("paired_moves"), rd("pairing_measures"), rd("teamwork_by_front"), rd("run_outliers")
BD, GPH, CHO, EA = rd("b_vs_d"), rd("goal_phase"), rd("path_fig_choices"), rd("event_aligned_speed")
FAIL = rd("failures")

fm = lambda t, f, r: pick(FM, task=t, front=f, rear=r)
fp = lambda t, c: pick(FP, task=t, **{"class": c})
fc = lambda t, c, fr: pick(FC, task=t, **{"class": c}, front=fr)
se = lambda t, d: pick(SE, task=t, design=d)
fh = lambda t, d, p, pos: pick(FH, task=t, design=d, partner=p, position=pos)
cw = lambda t, c: pick(CW, task=t, **{"class": c})
ca = lambda t: pick(CA, task=t)
rs = lambda t, c: pick(RS, task=t, **{"class": c})
tc = lambda t, c: pick(TC, task=t, **{"class": c})
ds = lambda t, c: pick(DS, task=t, **{"class": c})
po = lambda t, c: pick(PO, task=t, **{"class": c})
ec = lambda t, c: pick(EC, task=t, **{"class": c})
scf = lambda t, p: pick(SCF, task=t, pair=p)
scl = lambda t, c: pick(SCL, task=t, **{"class": c})
vs = lambda t: pick(VS, task=t)
sw = lambda t, c: pick(SW, task=t, **{"class": c})
sp = lambda t: pick(SP, task=t)
sf = lambda t, tg: pick(SF, task=t, target=tg)
lb = lambda t, m: pick(LB, task=t, model=m)
pm = lambda t, a, b, m: pick(PM, task=t, class_1=a, class_2=b, measure=m)
pme = lambda t, c, m: pick(PME, task=t, **{"class": c}, outcome="success", measure=m)
tw = lambda t, p, fr: pick(TW, task=t, pair=p, front=fr)
bd = lambda t, k, p, pos: pick(BD, task=t, kind=k, partner=p, position=pos)
gph = lambda t, c, g: pick(GPH, task=t, **{"class": c}, group=g)
cho = lambda name: pick(CHO, figure=name)

n_files, n_trips = C02["files"], C02["trips"]
along = {t: 64 - C15["scenes_across"][t] for t in T3}
across = C15["scenes_across"]
OUTC = C02["outcomes"]
n_to = OUTC["timeout"]
to_n = lambda c, s=None: sum(int(r["n"]) for r in TT if r["class"] == c and (s is None or r["sub"] == s))
to_goal = to_n("at_goal_unsettled")

# collisions as a whole (from the per-trip failure table)
COL = [r for r in FAIL if r["outcome"] == "collision"]
col_kind = Counter((r["hit_kind"], r["obj"]) for r in COL)
col_rel = Counter(r["obj_rel"] for r in COL if r["obj_rel"])
col_speed = [float(r["end_speed"]) for r in COL]
col_speed_med = statistics.median(col_speed)
col_fast = sum(v > 0.35 for v in col_speed) / len(col_speed)
ea = lambda c, t: pick(EA, outcome="collision", **{"class": c}, t=t)

# early collisions at 1 obstacle among A, B, D
E1 = [r for r in COL if r["task"] == "T1" and float(r["time"]) < 6 and r["g0"] in ("A", "B", "D") and r["g1"] in ("A", "B", "D")]
e1_scenes = len({r["i"] for r in E1})
e1_hit = Counter((r["hit_group"], r["hit_front_at_start"]) for r in E1)
p5 = cho("P5_T1")
p5_scenes, p5_counts = p5["scene"].split(), [int(x) for x in p5["value"].split()]


def early_all(t):
    e = [r for r in COL if r["task"] == t and float(r["time"]) < 6 and r["g0"] in ("A", "B", "D") and r["g1"] in ("A", "B", "D")]
    return len(e), len({r["i"] for r in e})


# B with D per keep run / per D run
def keep_row(t, k):
    rr = [r for r in BR if r["task"] == t and r["keep"] == k]
    g = [r for r in GP if r["task"] == t and r["pairing"] == "B-D" and r["run_1"] == k]
    a = [r for r in GP if r["task"] == t and r["pairing"] == "A-B" and r["run_2"] == k]
    s = lambda rows, c: sum(int(r[c]) for r in rows)
    return {"n": s(rr, "n"), "success": s(rr, "success"), "collision": s(rr, "collision"), "timeout": s(rr, "timeout"),
            "creep": s(rr, "creeping_or_circling"), "parked": s(rr, "parked_outside"),
            "reached": s(g, "reached_1m"), "settled": s(g, "settled"), "a_reached": s(a, "reached_1m"), "a_settled": s(a, "settled")}


KEEPS = ["keep_s1", "keep_s2", "keep_s3", "keep_s4"]
KR = {(t, k): keep_row(t, k) for t in T3 for k in KEEPS}
bd_to = {t: sum(KR[t, k]["timeout"] for k in KEEPS) for t in T3}
gp_bd_t1 = [r for r in GP if r["task"] == "T1" and r["pairing"] == "B-D" and r["not_settled_min_dist_p50"] != ""]
plb = {}
for r in BR:
    if r["task"] == "T1":
        a = plb.setdefault(r["plb"], [0, 0])
        a[0] += int(r["success"])
        a[1] += int(r["n"])

# detach names
det_r1 = C02["end_event_forms"]["detach:robot#"]
T_EV = None  # the split robot0 / robot1 is in key_numbers.txt only as text; read it from there
kn = (TAB / "key_numbers.txt").read_text().splitlines()
det_line = next(line for line in kn if line.startswith("== detach named robot1:"))
det1, det0 = det_line.split("robot1:")[1].split("robot0:")[0].strip(), det_line.split("robot0:")[1].strip()

se_diffs = [100 * float(se(t, d)["diff"]) for t in T3 for d in "ABCD"]
se_all_include_zero = all(float(se(t, d)["lo95"]) < 0 < float(se(t, d)["hi95"]) for t in T3 for d in "ABCD")
own_short = lambda t, pre: [100 * float(r["shorter_share"]) for r in SO if r["task"] == t and r["run"].startswith(pre) and r["shorter_share"] != ""]
rng3 = lambda pre: t3(lambda t: f"{min(own_short(t, pre)):.0f}–{max(own_short(t, pre)):.0f}")
chg = [100 * float(scl(t, c)["changed_side_share"]) for t in T3 for c in ("A-A", "A-B", "A-D", "B-B", "B-D", "D-D")]

# ------------------------------------------------------------------------------------------------ pieces of text
S = []  # sections

# ---- title and conclusions
ab = lambda t: fp(t, "A-B")
ad = lambda t: fp(t, "A-D")
S.append(f"""
<h1>Arena 深入分析：路徑、速度與失敗原因</h1>
<div class="sub">Who Leads?（RPL 2026 第 8 組）｜2026-12-27｜給 Lucas｜第一部分（第 0–16 節）：每一趟記下來的桿子中心路徑；第二部分（T1–T9）：完整軌跡 trace，三批都已納入</div>

<div class="box"><b>結論（依影響大小排序）</b>
<ol>
<li><b>誰站在桿子前端，比「跟誰搭檔」更能決定成敗。</b>同一個場景、同樣兩台機器人，只把座位對調：A 配 B 時，A 在前端的成功率是
{t3(lambda t: p1(ab(t)["success_first_in_front"]))}%，B 在前端是 {t3(lambda t: p1(ab(t)["success_second_in_front"]))}%
（1 / 4 / 8 個障礙物，每種座位 {t3(lambda t: n(ab(t)["trips_each"]))} 趟），相差
{t3(lambda t: sg(100 * float(ab(t)["diff_scene_mean"])))} 個百分點。A 配 D 一樣。A 在前、B 在後的成績不輸 A 配 A。（第 1 節）</li>
<li><b>原因是 B 和 D 在前端時會直接撞上障礙物。</b>B 在前端時，自己撞到的比例是 {t3(lambda t: p1(fh(t, "B", "any", "front")["hit_rate"]))}%，
在後端只有 {t3(lambda t: p1(fh(t, "B", "any", "rear")["hit_rate"]))}%；A 在前端是 {t3(lambda t: p1(fh(t, "A", "any", "front")["hit_rate"]))}%。
這個比例幾乎不隨夥伴的設計改變，D 和 B 一樣。撞上去的時候桿子還在全速前進（最後一秒的速度中位數 {col_speed_med:.2f} m/s）。（第 2 節）</li>
<li><b>B 的訓練配方（相對於對照組 D）沒有改變前端會撞這件事，改變的是「到了終點能不能停穩」。</b>所以配 A、配 C 時 B 和 D 沒有差別
（配 A：B − D = {t3(lambda t: sg(100 * float(bd(t, "family", "A", "all")["diff"])))} 個百分點），
配 Lucas 自己的練習用和驗證用機器人、配會跟著走的腳本時才拉開
（配驗證用機器人：{t3(lambda t: sg(100 * float(bd(t, "family", "LH", "all")["diff"])))}）。（第 3 節）</li>
<li><b>超時幾乎都不是「卡在路上」，而是「到了終點附近卻停不穩」。</b>全部 {n(n_to)} 趟超時裡，有 {n(to_goal)} 趟（{p0(to_goal / n_to)}%）
結束時桿子離終點不到 1 m。A 配 <code>L_easy</code> 就是這種：{p1(rs("T1", "A+L_easy")["got_within_1m"])}% 的趟到了 1 m 內，成功只有
{p1(rs("T1", "A+L_easy")["success"])}%（1 個障礙物）。（第 4、5 節）</li>
<li><b>B 配 D 的成績差在終點，而且看是哪一個 keep run。</b>1 個障礙物時，到了 1 m 內之後能停穩的比例：
{"、".join(f"{k} {p0(KR['T1', k]['settled'] / KR['T1', k]['reached'])}%" for k in KEEPS)}；四個 run 的碰撞數幾乎一樣。（第 6 節）</li>
<li><b>C 只能站前端。</b>C 在後端時，不管前面是誰，桿子有
{min(100 * float(fc(t, c, f)["detach_share"]) for t in T3 for c, f in (("A-C", "first"), ("B-C", "first"), ("C-D", "second"))):.0f}–{max(100 * float(fc(t, c, f)["detach_share"]) for t in T3 for c, f in (("A-C", "first"), ("B-C", "first"), ("C-D", "second"))):.0f}%
的趟被扯掉；C 配 C 完全沒有成功。（第 7 節）</li>
<li><b>走障礙物的哪一邊：混合搭檔多半走 B（或 D）自己那一邊。</b>在 A 和 B 各自慣走的邊不同的場景，A 配 B 只有
{t3(lambda t: p0(scf(t, "A-B")["differ_took_first_own_side"]))}% 的趟走 A 那一邊；也就是 A 走了夥伴那一邊。（第 9 節）</li>
<li><b>場景本身的難度只解釋一小部分</b>（成功與否的變異中，場景佔 {t3(lambda t: p0(vs(t)["scene"]))}%，設計配對佔
{t3(lambda t: p0(vs(t)["of_which_pair_of_designs"]))}%）；同一場景、同樣兩台機器人換座位就佔
{t3(lambda t: p0(vs(t)["seat_order_within_cell"]))}%（含無法分開的隨機成分）。成功的那些趟，各種搭檔走得差不多一樣快。（第 10、11 節）</li>
</ol></div>

<div class="box warn"><b>這份報告的性質</b>
<ul>
<li>Arena 是 Lucas 事先登記的計畫以外的額外比較。B 和 D 出自同一個起點模型，所以 B 配 B、B 配 D、D 配 D 不算 zero-shot。<code>GB_s5x</code> 四台是驗證用機器人，
而且三種難度用到的台數不同（4 / 2 / 3 台）。</li>
<li>除了標成「事先寫在 ARENA_METRICS.md」的幾項之外，這裡的每一個發現都是<b>結果打開之後</b>才找到的（探索性），沒有事先預測，也沒有做任何檢定。</li>
<li>第一部分只用到每趟紀錄裡的結局、時間、最後一個事件，以及每 0.2 秒一點的<b>桿子中心位置</b>。機器人各自的位置、桿子的角度、動作和受力都不在裡面，
所以「前端」指的是<b>出發時</b>離終點較近的那一端，「誰撞的」來自最後一個事件的名稱。這些要等完整軌跡（trace）才能確認，會加在第二部分。</li>
<li>「路徑圖」畫的是實際記錄下來的桿子中心路徑，不是示意圖；看得到兩台機器人的回放要等 trace。</li>
<li>每一節標題下方標明：是不是探索性、有沒有用另一支獨立的程式算過第二次。數字全部由產生這份報告的程式從表格讀出，沒有手打。</li>
</ul></div>
""")

# ---- 0 data
S.append(f"""
<h2 class="pb">0. 資料和幾個名詞</h2>
<p>Key 2026 的 {n(n_files)} 個紀錄檔、共 {n(n_trips)} 趟。14 台受測機器人：A = Ryan 最終版（<code>P5H</code> 4 個 run）、B = Lucas 最終版（<code>keep</code> 4 個）、
C = Ryan 對照組（<code>B640x4</code> 2 個，訓練時只當過帶路的一方）、D = Lucas 對照組（<code>PLB</code> 4 個）。它們彼此配，也跟 14 個夥伴配（Ryan 的 6 個腳本、Lucas 的 2 個腳本、
2 台練習用機器人、4 台驗證用機器人）。每種難度 64 個場景，兩種座位都跑。以下三個數字用斜線分開時，一律是 1 / 4 / 8 個障礙物。</p>
<ul>
<li><b>結局</b>：成功 {n(OUTC["success"])}、碰撞 {n(OUTC["collision"])}、桿子被扯掉 {n(OUTC["detach"])}、超時 {n(OUTC["timeout"])}。成功的條件是桿子中心進到終點 0.25 m 內、
速度不超過 0.05 m/s，維持 2 秒；時限 45 秒；速度上限 0.5 m/s。</li>
<li><b>前端、後端</b>：出發時桿子大致順著前進方向（桿子方向和「起點到終點」方向的夾角餘弦絕對值大於 0.3），離終點較近的那一端叫前端。這樣的場景有
{t3(lambda t: along[t])} 個；其餘 {t3(lambda t: across[t])} 個場景桿子是橫著出發的，另外算。每個場景兩種座位都跑，所以同一個場景裡兩台機器人各當一次前端。</li>
<li><b>到了</b>：桿子中心曾經進到終點 1 m 內。<b>停穩</b>：那一趟最後成功。</li>
<li><b>區間</b>：方括號是 95% bootstrap 區間，重抽的單位是場景。</li>
</ul>
""")

# ---- 1 front
PAIRS6 = [("A-B", "A", "B"), ("A-D", "A", "D"), ("B-D", "B", "D"), ("A-C", "A", "C"), ("B-C", "B", "C"), ("C-D", "C", "D")]
rows1 = []
for c, a, b in PAIRS6:
    for t in T3:
        r = fp(t, c)
        rows1.append([f"<b>{a} 配 {b}</b>" if t == "T1" else "", t[1], f"{p1(r['success_first_in_front'])}%", f"{p1(r['success_second_in_front'])}%",
                      f"{sg(100 * float(r['diff_scene_mean']))} {ci(r['lo95'], r['hi95'])}", f"{r['scenes_first_better']} / {r['scenes_second_better']}",
                      f"{n(r['trips_each'])}（{r['scenes']} 個場景）"])
mat = lambda f, r: t3(lambda t: p0(fm(t, f, r)["success_share"]))
S.append(f"""
<h2>1. 誰站在桿子前端，決定了大部分的成敗</h2>
{tags(EX, TW3)}
<p><b>一句話：</b>同一個場景、同樣兩台機器人，只把座位對調，A 配 B 的成功率就差 {t3(lambda t: f"{100 * float(ab(t)['diff_scene_mean']):.0f}")} 個百分點。
A 在前端、B 或 D 在後端，成績和 A 配 A 一樣好；B 或 D 在前端就差很多，不管後面是誰。</p>
{fig("R01_front_rear_matrix", "圖 1-1　成功率（%）。列 = 出發時在前端的設計，欄 = 在後端的設計；只算桿子順著前進方向出發的場景。同設計的格子含不同 run 和自己的複本。")}
{table(["配對（前者 / 後者）", "障礙物", "前者在前端", "後者在前端", "差（百分點）[95%]", "前者較好 / 後者較好的場景數", "每種座位的趟數"], rows1, "nw")}
<ul>
<li>8 個障礙物時，A、B、D 之間的成績幾乎只看前端是誰：A 在前端 {" / ".join(p0(fm("T8", "A", r)["success_share"]) for r in "ABD")}%（後端依序是 A / B / D），
B 在前端 {" / ".join(p0(fm("T8", "B", r)["success_share"]) for r in "ABD")}%，D 在前端 {" / ".join(p0(fm("T8", "D", r)["success_share"]) for r in "ABD")}%。</li>
<li>A 在前、B 在後（{mat("A", "B")}%）不輸 A 配 A（{mat("A", "A")}%）。所以 B、D 的弱點是「站在前端時做的事」，不是「跟陌生夥伴一起搬」這件事本身。</li>
<li>A 配 B 的失敗怎麼分：A 在前端時碰撞佔 {t3(lambda t: p1(fc(t, "A-B", "first")["collision_share"]))}%，B 在前端時佔
{t3(lambda t: p1(fc(t, "A-B", "second")["collision_share"]))}%；超時和桿子被扯掉差不多（超時 {t3(lambda t: p1(fc(t, "A-B", "first")["timeout_share"]))}% 對
{t3(lambda t: p1(fc(t, "A-B", "second")["timeout_share"]))}%）。桿子橫著出發時，A 配 B 的成功率是 {t3(lambda t: p1(fc(t, "A-B", "across")["success_share"]))}%
（{t3(lambda t: n(fc(t, "A-B", "across")["n"]))} 趟）。</li>
<li>把 28 個夥伴全部合起來看（A、B、D 每個位置 {t3(lambda t: n(se(t, "B")["n_front"]))} 趟）：B 在前端成功 {t3(lambda t: p1(se(t, "B")["success_in_front"]))}%，在後端
{t3(lambda t: p1(se(t, "B")["success_at_rear"]))}%；D 是 {t3(lambda t: p1(se(t, "D")["success_in_front"]))}% 對 {t3(lambda t: p1(se(t, "D")["success_at_rear"]))}%；
A 是 {t3(lambda t: p1(se(t, "A")["success_in_front"]))}% 對 {t3(lambda t: p1(se(t, "A")["success_at_rear"]))}%；C 是
{t3(lambda t: p1(se(t, "C")["success_in_front"]))}% 對 {t3(lambda t: p1(se(t, "C")["success_at_rear"]))}%。</li>
<li>「拿第 0 端還是第 1 端」本身沒有影響：四個設計、三種難度的差都在 {sg(min(se_diffs))} 到 {sg(max(se_diffs))} 個百分點之間，
{"每一個區間都包含 0" if se_all_include_zero else "有的區間不含 0"}。所以差別來自「誰在前面」，不是來自端點的編號。</li>
<li>用場景來預測成敗的 logit 模型，再加上「前端是哪個設計」，McFadden R² 從 {t3(lambda t: f2(lb(t, "scene")["mcfadden_r2"]))} 升到
{t3(lambda t: f2(lb(t, "scene+front")["mcfadden_r2"]))}；再加後端和兩者的交互作用是 {t3(lambda t: f2(lb(t, "scene+front x rear")["mcfadden_r2"]))}。</li>
</ul>
{fig("R02_outcome_by_front", "圖 1-2　同樣兩個設計，依出發時誰在前端分開看結局。綠 = 成功，橘 = 碰撞，粉紅 = 桿子被扯掉，藍 = 超時。數字是成功率。")}
{fig("P1_T1_front_contrast", f"圖 1-3　實際路徑，1 個障礙物的場景 {cho('P1_T1')['scene']}。上排兩張是同樣的 A、B 機器人，只差在誰在前端。這是座位差別最大的一個場景（挑選規則見第 14 節），不是典型場景；每張小圖的標題是那張圖裡的實際趟數。")}
{fig("P1_T8_front_contrast", f"圖 1-4　同樣的比較，8 個障礙物的場景 {cho('P1_T8')['scene']}。")}
{limits("「前端」只看出發時的姿勢。如果兩台機器人出發後很快把桿子轉過來，出發時的前端就不是途中的前端；這要看 trace 裡桿子的角度。每個場景、每種座位只有一趟，沒有重複，所以單一場景裡「換座位造成的差別」和「運氣」分不開，要看很多場景合起來的結果。")}
{src("<code>scripts/06_front_rear.py</code> → <code>front_rear_matrix.csv</code>、<code>front_rear_paired.csv</code>、<code>front_rear_classes.csv</code>、<code>seat_effect.csv</code>；<code>08_scenes.py</code> → <code>logit_blocks.csv</code>。第二次計算：<code>15_second_counts.py</code>（矩陣 " + str(C15["front_rear_matrix_cells_equal"]) + " 格全部相同）；orchestrator 的 <code>verify_deep/front.py</code> 也得到相同的數字。")}
""")

# ---- 2 collisions
hr = lambda t, d, pos: float(fh(t, d, "any", pos)["hit_rate"])
hit_ratio_rear = [hr(t, d, "front") / hr(t, d, "rear") for t in T3 for d in "BD"]
hit_ratio_A = [hr(t, d, "front") / hr(t, "A", "front") for t in T3 for d in "BD"]
hit_rows = []
for d in "BDA":
    hit_rows.append([f"<b>{d}</b>", t3(lambda t: f"{p1(fh(t, d, 'any', 'front')['hit_rate'])}%"), t3(lambda t: f"{n(fh(t, d, 'any', 'front')['hits'])}"),
                     t3(lambda t: f"{p1(fh(t, d, 'any', 'rear')['hit_rate'])}%"), t3(lambda t: f"{n(fh(t, d, 'any', 'rear')['hits'])}")])
who_rows = []
for t in T3:
    r, c = cw(t, "A-B"), ca(t)
    who_rows.append([t[1], n(r["collisions"]), n(r["first_robot_hits"]),
                     f"{n(r['second_robot_hits'])}（障礙物 {n(r['second_robot_obstacle'])}、牆 {n(r['second_robot_wall'])}）", f"{n(r['bar_hits'])}（{p1(r['bar_share'])}%）",
                     f"{p0(1 - float(r['first_share_of_robot_hits']))}%", f"{c['B_robot_obstacle_mine']} / {c['B_robot_obstacle_theirs']}，{c['A_robot_obstacle_mine']} / {c['A_robot_obstacle_theirs']}"])
rel_n = sum(col_rel.values())
S.append(f"""
<h2 class="pb">2. 碰撞：B 或 D 在前端時，全速撞上障礙物</h2>
{tags(EX, TW3, '<span class="t once">A 配 B 以外的碰撞率、速度：只算過一次</span>')}
<p><b>一句話：</b>站前端時，自己撞到障礙物的比例 B 是 {t3(lambda t: p0(fh(t, "B", "any", "front")["hit_rate"]))}%、D 是 {t3(lambda t: p0(fh(t, "D", "any", "front")["hit_rate"]))}%，
是同一個設計站後端時的 {rng(hit_ratio_rear)} 倍，也是 A 站前端時的 {rng(hit_ratio_A)} 倍；這個比例幾乎不看夥伴是誰。撞的時候桿子沒有減速。</p>
{fig("R03_hit_rate_by_position", f"圖 2-1　一台機器人「自己撞到障礙物或牆」的趟數比例，依設計和出發位置分。夥伴是 A、B、C、D 合計，每一格 {t3(lambda t: n(fh(t, 'B', 'any', 'front')['robot_trips']))} 機器人趟。")}
{table(["機器人", "在前端：自己撞到的比例", "次數", "在後端：自己撞到的比例", "次數"], hit_rows)}
<ul>
<li>B 在前端時，依後端夥伴的設計分：配 A {t3(lambda t: p1(fh(t, "B", "A", "front")["hit_rate"]))}%、配 B {t3(lambda t: p1(fh(t, "B", "B", "front")["hit_rate"]))}%、
配 D {t3(lambda t: p1(fh(t, "B", "D", "front")["hit_rate"]))}%（每格 {t3(lambda t: n(fh(t, "B", "A", "front")["robot_trips"]))} 趟）。後面是自己人還是陌生人，差不多。</li>
<li>全部 {n(len(COL))} 次碰撞：機器人撞障礙物 {n(col_kind[("robot", "obstacle")])}、機器人撞外牆 {n(col_kind[("robot", "arena")])}、桿子撞障礙物 {n(col_kind[("bar", "obstacle")])}、
無法判斷 {n(col_kind[("unknown", "")])}。</li>
<li>撞到的障礙物相對於桿子最後一秒的行進方向（那一秒桿子有移動超過 5 cm 的 {n(rel_n)} 次）：在正前方 60 度內 {n(col_rel["ahead"])} 次（{p0(col_rel["ahead"] / rel_n)}%）、
在側面 {n(col_rel["beside"])} 次、在後方 {n(col_rel["behind"])} 次。</li>
<li>碰撞前最後一秒，桿子速度的中位數是 {col_speed_med:.3f} m/s（上限 0.5），{p1(col_fast)}% 超過 0.35 m/s。撞之前沒有減速：A 配 B 的碰撞，撞前 5.9 秒的平均速度
{float(ea("A-B", "-5.9")["mean_speed"]):.3f} m/s，撞前 0.1 秒 {float(ea("A-B", "-0.1")["mean_speed"]):.3f} m/s（{n(ea("A-B", "-0.1")["n"])} 次，三種難度合計）。</li>
<li>A 配 B 的碰撞發生在第 {t3(lambda t: f1(pick(rd("collision_where"), task=t, **{"class": "A-B"})["time_p50"]))} 秒（中位數），那時只走了路線的
{t3(lambda t: p0(pick(rd("collision_where"), task=t, **{"class": "A-B"})["prog_p50"]))}%。</li>
</ul>
{fig("R05_collision_when_speed", "圖 2-2　左：碰撞發生的時間（累積比例）。中：碰撞前最後一秒的桿子速度，大多貼近速度上限。右：碰撞前 6 秒的平均速度，沒有往下掉。三種難度合計。")}
<h3>A 配 B：到底是誰撞的（orchestrator 要我確認的那個數）</h3>
{table(["障礙物", "碰撞趟數", "A 機器人撞的", "B 機器人撞的", "桿子撞的（佔碰撞的比例）", "機器人撞的裡面 B 佔", "和 arena_why.py 對照（我 / 它）：B 撞障礙物，A 撞障礙物"], who_rows)}
<p>三種難度下，我的計數和另一個 session 的 <code>arena_why.py</code> 完全一致。B 撞的那些，B 在前端時 {t3(lambda t: n(fh(t, "B", "A", "front")["hits"]))} 次，在後端
{t3(lambda t: n(fh(t, "B", "A", "rear")["hits"]))} 次（其餘是桿子橫著出發的場景）。</p>
{limits("「全速」是桿子中心的速度，撞到的那台底盤當下怎麼動，路徑看不出來。前端那台是自己把方向對著障礙物開過去，還是被後面那台推著走，要看 trace 裡兩個座位的動作和手腕受力。另外，環境只把「接近速度 0.15 m/s 以上、或接觸超過 1 秒」算成碰撞，輕輕擦到不算。")}
{src("<code>05_failures.py</code> → <code>failures.csv</code>、<code>collision_who.csv</code>、<code>collision_where.csv</code>；<code>06_front_rear.py</code> → <code>front_hit_rates.csv</code>；<code>12_figs_motion.py</code> → <code>event_aligned_speed.csv</code>。A 配 B「誰撞的」算了三次（我的兩支程式和 <code>arena_why.py</code>），A、B、D 依位置的碰撞率 orchestrator 的 <code>verify_deep/who_hits.py</code> 也算出相同的數字。")}
""")

# ---- 3 question (a): B against D
BD_ORDER = [("family", "A", "A（4 個 run）"), ("family", "C", "C（2 個 run）"), ("partner", "L_firm", "<code>L_firm</code>"), ("partner", "R_insists", "<code>R_insists</code>"),
            ("partner", "R_switch_B", "<code>R_switch_B</code>"), ("partner", "R_leads", "<code>R_leads</code>"), ("partner", "R_switch_A", "<code>R_switch_A</code>"),
            ("partner", "R_passive", "<code>R_passive</code>"), ("partner", "R_follows", "<code>R_follows</code>"), ("partner", "L_easy", "<code>L_easy</code>"),
            ("family", "LP", "練習用機器人（2 台）"), ("family", "LH", "驗證用機器人（4 / 2 / 3 台）")]
rows_a1, rows_a2 = [], []
for k, p, name in BD_ORDER:
    met = "　<small>B 訓練時見過</small>" if bd("T1", k, p, "all")["B_met_in_training"] == "1" else ""
    rows_a1.append([name + met, t3(lambda t: p0(bd(t, k, p, "all")["success_B"])), t3(lambda t: p0(bd(t, k, p, "all")["success_D"])),
                    t3(lambda t: sg(100 * float(bd(t, k, p, "all")["diff"]), 0)),
                    t3(lambda t: p0(bd(t, k, p, "all")["reached_1m_B"])) + "<br>" + t3(lambda t: p0(bd(t, k, p, "all")["reached_1m_D"])),
                    t3(lambda t: p0(bd(t, k, p, "all")["settled_of_reached_B"])) + "<br>" + t3(lambda t: p0(bd(t, k, p, "all")["settled_of_reached_D"]))])
    f_, r_ = bd("T1", k, p, "front"), bd("T1", k, p, "rear")
    rows_a2.append([name.split("（")[0], f"{p0(f_['success_B'])} / {p0(f_['success_D'])}", f"{sg(100 * float(f_['diff']), 0)} {ci(f_['lo95'], f_['hi95'], d=0)}",
                    f"{p0(r_['success_B'])} / {p0(r_['success_D'])}", f"{sg(100 * float(r_['diff']), 0)} {ci(r_['lo95'], r_['hi95'], d=0)}",
                    f"{p0(f_['own_hit_B'])} / {p0(f_['own_hit_D'])}", f"{p0(f_['timeout_B'])} / {p0(f_['timeout_D'])}", f"{p0(r_['timeout_B'])} / {p0(r_['timeout_D'])}"])
gb55 = bd("T1", "partner", "GB_s55", "all")
gb53_8 = bd("T8", "partner", "GB_s53", "all")
S.append(f"""
<h2 class="pb">3. B 的訓練配方在 arena 裡到底改變了什麼（相對於對照組 D）</h2>
{tags(EX, ONCE)}
<p>有人問：A 配 B（{t3(lambda t: p0(po(t, "A-B")["success_share"]))}%）和 A 配 D（{t3(lambda t: p0(po(t, "A-D")["success_share"]))}%）差不多，B 配 C
（{t3(lambda t: p0(po(t, "B-C")["success_share"]))}%）也沒有比 D 配 C（{t3(lambda t: p0(po(t, "C-D")["success_share"]))}%）高，那 B 的配方到底改變了什麼？
下面把 B 和 D 放在<b>同一個夥伴</b>旁邊比，再依座位拆開。</p>
<div class="box"><b>直接回答</b>
<ol>
<li><b>配 A、配 C：沒有改變。</b>B − D 的成功率差是 {t3(lambda t: sg(100 * float(bd(t, "family", "A", "all")["diff"])))}（配 A）和
{t3(lambda t: sg(100 * float(bd(t, "family", "C", "all")["diff"])))}（配 C）個百分點，前端、後端分開看也一樣。原因在第 1、2 節：配 A 時主要的失敗是「B 或 D 在前端撞上障礙物」，
而 B 的配方沒有改變這件事。B 和 D 在前端自己撞到的比例幾乎相同（{t3(lambda t: p1(fh(t, "B", "any", "front")["hit_rate"]))}% 對
{t3(lambda t: p1(fh(t, "D", "any", "front")["hit_rate"]))}%）。到了終點之後，A 自己就會把桿子停穩，所以 B 多學到的那一點派不上用場。</li>
<li><b>改變的是「到了終點能不能停穩」。</b>B 和 D 把桿子帶到終點 1 m 內的比例幾乎一樣（下表第 5 欄）；差在到了之後。配練習用機器人，到了以後停穩的比例 B 是
{t3(lambda t: p0(bd(t, "family", "LP", "all")["settled_of_reached_B"]))}%，D 是 {t3(lambda t: p0(bd(t, "family", "LP", "all")["settled_of_reached_D"]))}%；
配驗證用機器人是 {t3(lambda t: p0(bd(t, "family", "LH", "all")["settled_of_reached_B"]))}% 對 {t3(lambda t: p0(bd(t, "family", "LH", "all")["settled_of_reached_D"]))}%。</li>
<li><b>對象是誰：</b>Lucas 自己的 GB / GP 機器人，以及會跟著走或比較被動的腳本（<code>R_passive</code>、<code>R_follows</code>、<code>R_switch_A</code>、<code>L_easy</code>）。
成功率的差：練習用機器人 {t3(lambda t: sg(100 * float(bd(t, "family", "LP", "all")["diff"]), 0))}、驗證用機器人
{t3(lambda t: sg(100 * float(bd(t, "family", "LH", "all")["diff"]), 0))}、<code>R_passive</code> {t3(lambda t: sg(100 * float(bd(t, "partner", "R_passive", "all")["diff"]), 0))} 個百分點。
對自己會往前推的夥伴（<code>L_firm</code>、<code>R_insists</code>、<code>R_switch_B</code>）幾乎沒差。</li>
<li><b>哪個座位：</b>兩個座位都有。1 個障礙物時，配驗證用機器人，B 在前端比 D 高 {sg(100 * float(bd("T1", "family", "LH", "front")["diff"]), 0)}、在後端高
{sg(100 * float(bd("T1", "family", "LH", "rear")["diff"]), 0)} 個百分點；配 <code>R_passive</code> 則是前端差得多（{sg(100 * float(bd("T1", "partner", "R_passive", "front")["diff"]), 0)} 對
{sg(100 * float(bd("T1", "partner", "R_passive", "rear")["diff"]), 0)}）。</li>
<li><b>例外：</b><code>GB_s55</code>（只在 1 個障礙物出場）D 反而比 B 高 {sg(-100 * float(gb55["diff"]), 0)} 個百分點 {ci(-float(gb55["hi95"]), -float(gb55["lo95"]), d=0)}；
8 個障礙物的 <code>GB_s53</code> 也是 D 略高（{sg(-100 * float(gb53_8["diff"]), 0)}）。</li>
</ol></div>
{fig("Qa_B_against_D", "圖 3-1　B（橘色圓點）對 D（粉紅方塊），同一個夥伴，1 個障礙物。左一、左二：成功率，B 或 D 在前端、在後端。左三：到了終點 1 m 內之後停穩的比例。最右：B 或 D 在前端時自己撞到的比例，兩者幾乎重疊。")}
{table(["夥伴", "B 成功率 %", "D 成功率 %", "B − D（百分點）", "到了 1 m 內 %<br><small>上 B、下 D</small>", "到了之後停穩 %<br><small>上 B、下 D</small>"], rows_a1)}
<p class="cap">全部座位合計，1 / 4 / 8 個障礙物。每格的趟數：對一個腳本或一台機器人是 512 趟，A 是 2,048 趟，C 是 1,024 趟。</p>
{table(["夥伴（1 個障礙物）", "在前端：成功 % B / D", "差 [95%]", "在後端：成功 % B / D", "差 [95%]", "在前端自己撞到 % B / D", "在前端超時 % B / D", "在後端超時 % B / D"], rows_a2, "small nw")}
{limits("B 訓練時就跟 <code>L_easy</code> 和兩台練習用機器人練過，所以這幾列不算沒見過；驗證用機器人和練習用機器人是同一類的 Lucas 模型。這裡看到的是「B 比 D 會停」，至於 B 是怎麼停的（自己先煞車、還是順著夥伴停），路徑看不出來。B 和 D 各只有 4 個訓練 run。")}
{src("<code>scripts/18_b_vs_d.py</code> → <code>tables/b_vs_d.csv</code>（區間：場景重抽 2,000 次）。")}
""")

# ---- 4 time-outs
to_rows = [["離終點 1 m 內，還在慢慢移動或繞圈", n(to_n("at_goal_unsettled", "creeping_or_circling")), p1(to_n("at_goal_unsettled", "creeping_or_circling") / n_to) + "%"],
           ["離終點 1 m 內，停在 0.25 m 圈外不動", n(to_n("at_goal_unsettled", "parked_outside")), p1(to_n("at_goal_unsettled", "parked_outside") / n_to) + "%"],
           ["最後 5 秒進過圈內，但沒有靜止滿 2 秒", n(to_n("at_goal_unsettled", "inside_moving")), p1(to_n("at_goal_unsettled", "inside_moving") / n_to) + "%"],
           ["還在路上、持續前進", n(to_n("on_the_way")), p1(to_n("on_the_way") / n_to) + "%"],
           ["有在動但沒有前進", n(to_n("wandering")), p1(to_n("wandering") / n_to) + "%"],
           ["停在別的地方", n(to_n("stalled")), p1(to_n("stalled") / n_to) + "%"],
           ["沒離開起點", n(to_n("never_left")), p2 if (p2 := f"{100 * to_n('never_left') / n_to:.2f}%") else ""]]
RS_CL = [("A-A", "A 配 A"), ("A-B", "A 配 B"), ("B-B", "B 配 B"), ("B-D", "B 配 D"), ("A+R_follows", "A 配 <code>R_follows</code>"), ("B+R_follows", "B 配 <code>R_follows</code>"),
         ("A+L_easy", "A 配 <code>L_easy</code>"), ("B+L_easy", "B 配 <code>L_easy</code>"), ("D+L_easy", "D 配 <code>L_easy</code>"), ("D+LH", "D 配驗證用機器人")]
rs_rows = [[name, n(rs("T1", c)["n"]), p1(rs("T1", c)["got_within_1m"]) + "%", p1(rs("T1", c)["got_inside_circle"]) + "%", p1(rs("T1", c)["success"]) + "%",
            p1(rs("T1", c)["settled_of_those_within_1m"]) + "%"] for c, name in RS_CL]
aa8 = tc("T8", "A-A")
kn_within = next(line for line in kn if "time-outs whose bar centre was at some time within 1 m" in line)
to_ever_1m, to_ever_in = kn_within.split("within 1 m:")[1].split(";")[0].strip(), kn_within.split("at some time:")[1].strip()
S.append(f"""
<h2 class="pb">4. 超時：幾乎都是「到了，但停不穩」</h2>
{tags(EX, '<span class="t ok">「結束時在 1 m 內」算過兩次，結果相同</span>', '<span class="t once">三個細分類只算過一次</span>')}
<p><b>一句話：</b>{n(n_to)} 趟超時裡有 {n(to_goal)} 趟（{p0(to_goal / n_to)}%）結束時桿子離終點不到 1 m。它們不是卡在路上，而是到了之後一直慢慢動、繞圈，
或停在 0.25 m 的圈外，直到 45 秒用完。</p>
{fig("R04_timeouts", "圖 4-1　左：全部超時在 45 秒那一刻桿子的狀態（藍 = 在終點 1 m 內）。右：1 個障礙物，各種搭檔「到了 1 m 內」「進過終點圈」「成功」的趟數比例；線越長，代表到了卻沒停穩的越多。")}
{table(["45 秒時桿子在做什麼", "趟數", "佔全部超時"], to_rows)}
<p>超時的趟裡，{n(to_ever_1m)} 趟曾經到過 1 m 內，{n(to_ever_in)} 趟曾經進到 0.25 m 的終點圈內。</p>
{table(["搭檔（1 個障礙物）", "趟數", "到了 1 m 內", "進過終點圈", "成功", "到了之後停穩的比例"], rs_rows)}
<ul>
<li>A 配 A 在 8 個障礙物時也有這個問題：{p1(float(aa8["timeouts"]) / float(aa8["trips"]))}% 的趟超時（{n(aa8["timeouts"])} / {n(aa8["trips"])}，其中 {n(aa8["parked_outside"])} 趟是停在圈外不動），
到了之後停穩的比例是 {p1(rs("T8", "A-A")["settled_of_those_within_1m"])}%。</li>
<li>事先的說法是「超時 = 沒有人帶頭，或兩台在繞圈」（<code>ARENA_METRICS.md</code> 第 4 節）。資料顯示要加一句：兩台其實把桿子搬到了；失敗的是「在 0.25 m 的圈內靜止 2 秒」這一步。</li>
</ul>
{limits("1 m 這個半徑是我定的；在離終點 0.9 m 的地方一直繞，也被算成「到了」。三個細分類用的門檻（最後 5 秒、路徑 0.10 m）也是我定的。兩台機器人在終點附近各自做了什麼（互相拉、一台停一台不停、兩台都停但位置讓桿子中心落在圈外），路徑分不出來，要看 trace。")}
{src("<code>05_failures.py</code> → <code>timeout_classes.csv</code>；<code>14_key_numbers.py</code> → <code>timeout_totals.csv</code>、<code>reach_vs_settle.csv</code>、<code>key_numbers.txt</code>；第二次計算：<code>15_second_counts.py</code>（" + n(C15["timeouts_ended_within_1m_of_goal"]) + " / " + n(C15["timeouts"]) + "）。")}
""")

# ---- 5 question (b): goal phase with L_easy
GQ = [("A+L_easy", "A 配 <code>L_easy</code>"), ("C+L_easy", "C 配 <code>L_easy</code>"), ("B+L_easy", "B 配 <code>L_easy</code>"), ("D+L_easy", "D 配 <code>L_easy</code>"),
      ("A+R_follows", "A 配 <code>R_follows</code>"), ("A+R_passive", "A 配 <code>R_passive</code>")]
g_rows = []
for c, name in GQ:
    g = gph("T1", c, "all")
    g_rows.append([name, f"{n(g['arrived'])} / {n(g['trips'])}", p0(g["success_of_arrived"]) + "%", p0(g["was_inside_share"]) + "%", f"{float(g['d_min_p50']):.2f} m",
                   f"{float(g['speed_p50_p50']):.2f} m/s", p0(g["never_slow_inside_share"]) + "%", f"{float(g['radius_last10_p50']):.2f} m",
                   f"{float(g['turns_p50']):.2f} 圈（{p0(g['turns_above_1_share'])}% 超過 1 圈）"])
gA, gC = gph("T1", "A+L_easy", "all"), gph("T1", "C+L_easy", "all")
gAf, gCf = gph("T1", "A+L_easy", "not_success"), gph("T1", "C+L_easy", "not_success")
S.append(f"""
<h2 class="pb">5. A 配 <code>L_easy</code> 為什麼幾乎全滅：終點階段的比較</h2>
{tags(EX, ONCE)}
<p>有人問：A 配 <code>R_passive</code> 成功 {t3(lambda t: p0(po(t, "A+R_passive")["success_share"]))}%、配 <code>R_follows</code> {t3(lambda t: p0(po(t, "A+R_follows")["success_share"]))}%，
配 <code>L_easy</code> 卻只有 {t3(lambda t: p0(po(t, "A+L_easy")["success_share"]))}%，而 C 配 <code>L_easy</code> 有 {t3(lambda t: p0(po(t, "C+L_easy")["success_share"]))}%。
下面只看「桿子第一次進到終點 1 m 內」之後的那一段（終點階段）。</p>
{fig("Qb_goal_phase_L_easy", "圖 5-1　1 個障礙物。上排：桿子第一次進到終點 1 m 內之後，離終點的距離（左）和速度（右）隨時間的變化；粗線是中位數，色帶是四分位。A 配 L_easy（藍色實線）停在離終點 0.6 m 左右、速度一直在 0.15 m/s 上下；A 配 Ryan 的兩個腳本（藍色虛線、點線）就能進圈並慢下來。下排：隨機抽 40 趟，以終點為原點畫出到達後的桿子中心路徑；虛線圓是 0.25 m 的終點圈，外圈是 1 m。")}
<div class="box"><b>從桿子中心的路徑看得到的</b>
<ol>
<li><b>A 配 <code>L_easy</code> 不是到不了。</b>1 個障礙物時 {n(gA["arrived"])} / {n(gA["trips"])} 趟到了 1 m 內，但只有 {p0(gA["was_inside_share"])}% 曾經進到 0.25 m 的終點圈，
最近只到 {float(gA["d_min_p50"]):.2f} m（中位數）。C 配 <code>L_easy</code> 有 {p0(gC["was_inside_share"])}% 進過圈，最近到 {float(gC["d_min_p50"]):.2f} m。</li>
<li><b>A 這邊桿子沒有慢下來。</b>終點階段的速度中位數是 {float(gA["speed_p50_p50"]):.2f} m/s，C 那邊是 {float(gC["speed_p50_p50"]):.2f} m/s；要算「靜止」得低於 0.05 m/s。
A 配 <code>L_easy</code> 有 {p0(gA["never_slow_inside_share"])}% 的趟從頭到尾沒有一刻是「在圈內而且夠慢」的，C 是 {p0(gC["never_slow_inside_share"])}%。</li>
<li><b>A 這邊桿子繞著終點轉。</b>最後 10 秒桿子離終點平均 {float(gA["radius_last10_p50"]):.2f} m（中位數），繞終點轉了 {float(gA["turns_p50"]):.2f} 圈（中位數），
{p0(gA["turns_above_1_share"])}% 的趟轉超過一整圈。圖 5-1 下排左邊那一團圓弧就是這個。</li>
<li><b>C 配 <code>L_easy</code> 是另一種失敗。</b>C 進得了圈、也慢得下來，到了之後有 {p0(gC["success_of_arrived"])}% 成功；沒成功的那些趟也有 {p0(gCf["was_inside_share"])}% 進過圈，
只是後來又漂出去，結束時離終點 {float(gCf["d_end_p50"]):.2f} m（A 沒成功的趟是 {float(gAf["d_end_p50"]):.2f} m）。</li>
<li>三種難度都是同一個樣子：A 配 <code>L_easy</code> 到了之後成功 {t3(lambda t: p0(gph(t, "A+L_easy", "all")["success_of_arrived"]))}%，終點階段速度中位數
{t3(lambda t: f2(gph(t, "A+L_easy", "all")["speed_p50_p50"]))} m/s；C 是 {t3(lambda t: p0(gph(t, "C+L_easy", "all")["success_of_arrived"]))}% 和
{t3(lambda t: f2(gph(t, "C+L_easy", "all")["speed_p50_p50"]))} m/s。</li>
</ol></div>
{table(["搭檔（1 個障礙物）", "到了 1 m 內的趟數", "到了之後成功", "進過終點圈", "離終點最近（中位數）", "終點階段速度（中位數）", "從沒有「在圈內又夠慢」", "最後 10 秒離終點", "繞終點轉的圈數（中位數）"], g_rows, "small")}
<p><b>解讀（不是資料本身）：</b><code>L_easy</code> 的程式（<code>envs/tidycarry/partners.py</code>）是完全順從的夥伴：它的指令就是「桿子現在的速度，加上手腕感受到的拉力方向」，自己沒有目標，也不會主動煞車。
所以只要桿子還在動，它就跟著繼續動；要停下來，得由另一台把桿子煞住。路徑顯示 A 沒有把桿子煞住（速度停在 0.15 m/s 左右、繞著終點轉），C 做得到一部分。
A 配 Ryan 自己的 <code>R_passive</code>、<code>R_follows</code> 就停得下來，這兩個腳本是 A 訓練時見過的。</p>
{limits("路徑只看得到桿子中心。A 在終點附近是一直往前推、還是有煞車但被 <code>L_easy</code> 順著帶走，要看 trace 裡兩邊的動作和手腕受力。繞圈也可能是桿子繞著其中一台在轉，這要看兩台底盤的位置。")}
{src("<code>scripts/19_goal_phase.py</code> → <code>tables/goal_phase.csv</code>、<code>goal_phase_curves.csv</code>、<code>goal_phase_trips.csv</code>。")}
""")

# ---- 6 B with D by keep run
k_rows = []
for k in KEEPS:
    r = KR["T1", k]
    k_rows.append([f"<code>{k}</code>", f"{p1(r['success'] / r['n'])}%（{n(r['success'])} / {n(r['n'])}）", n(r["collision"]), n(r["timeout"]), n(r["reached"]),
                   f"<b>{p1(r['settled'] / r['reached'])}%</b>", f"{p1(r['a_settled'] / r['a_reached'])}%",
                   " / ".join(p0(KR[t, k]["success"] / KR[t, k]["n"]) for t in ("T4", "T8")) + "%"])
S.append(f"""
<h2 class="pb">6. B 配 D：差在終點，而且看是哪一個 keep run</h2>
{tags(EX, '<span class="t ok">四個 run 的停穩比例算過兩次，結果相同</span>')}
<p><b>一句話：</b>1 個障礙物時，B 配 D 到終點 1 m 內的比例（{p1(rs("T1", "B-D")["got_within_1m"])}%）和 B 配 B（{p1(rs("T1", "B-B")["got_within_1m"])}%）一樣，
成功率卻只有 {p1(rs("T1", "B-D")["success"])}%。差多少要看是哪一個 keep run。</p>
{fig("R06_bd_settle_by_keep_run", "圖 6-1　到了終點 1 m 內之後，最後成功的比例，依 keep run 分。橘紅 = 配四個 D run，綠 = 同一個 keep run 配四個 A run。")}
{table(["keep run（1 個障礙物）", "成功率", "碰撞趟數", "超時趟數", "到了 1 m 內", "到了之後停穩", "同一個 run 配 A 時停穩", "4 / 8 個障礙物的成功率"], k_rows, "nw")}
<ul>
<li>1 個障礙物時 B 配 D 的 {n(bd_to["T1"])} 趟超時裡，{n(sum(KR["T1", k]["creep"] for k in KEEPS))} 趟是在 1 m 內慢慢動或繞圈，{n(sum(KR["T1", k]["parked"] for k in KEEPS))} 趟停在圈外不動。
這些趟裡桿子中心最近曾到離終點 {min(float(r["not_settled_min_dist_p50"]) for r in gp_bd_t1):.2f}–{max(float(r["not_settled_min_dist_p50"]) for r in gp_bd_t1):.2f} m（各 run 配對的中位數），
結束時卻在 {min(float(r["not_settled_final_dist_p50"]) for r in gp_bd_t1):.2f}–{max(float(r["not_settled_final_dist_p50"]) for r in gp_bd_t1):.2f} m：到了圈邊又漂走。</li>
<li>依 D 的 run 分，差距小得多：{"、".join(f"<code>{k}</code> {p1(v[0] / v[1])}%" for k, v in sorted(plb.items()))}。</li>
</ul>
{fig("P3_BD_goal_zoom", f"圖 6-2　實際路徑，B 配 D、1 個障礙物，終點附近放大（邊長 2.6 m）。左右是 keep_s4 超時最多的兩個場景（{' 和 '.join(cho('P3_T1')['scene'].split()[:2])}）；上排 keep_s4，下排 keep_s1，配的是同樣四個 D run。藍色圓圈 = 45 秒時桿子的位置。")}
{limits("四個 run 是很小的樣本，keep run 之間的高低可能只是訓練時的隨機差異；「到了但停不穩」這個描述不受影響。誰在終點繼續動、兩台各停在哪裡，要看 trace。")}
{src("<code>09_runs.py</code> → <code>bd_by_run.csv</code>、<code>bd_goal_phase.csv</code>；第二次計算：<code>15_second_counts.py</code>。")}
""")

# ---- 7 C
C3 = (("A-C", "first", "second"), ("B-C", "first", "second"), ("C-D", "second", "first"))
c_rear_det = [100 * float(fc(t, c, fr)["detach_share"]) for t in T3 for c, fr, _ in C3]
c_front_suc = [100 * float(fc(t, c, ff)["success_share"]) for t in T3 for c, _, ff in C3]
c_rows = []
for c, f_rear, f_front, other in (("A-C", "first", "second", "A"), ("B-C", "first", "second", "B"), ("C-D", "second", "first", "D")):
    c_rows.append([f"C 配 {other}", t3(lambda t: p1(fc(t, c, f_rear)["detach_share"])) + "%", t3(lambda t: p1(fc(t, c, f_rear)["success_share"])) + "%",
                   t3(lambda t: p1(fc(t, c, f_front)["detach_share"])) + "%", t3(lambda t: p1(fc(t, c, f_front)["success_share"])) + "%", t3(lambda t: n(fc(t, c, f_rear)["n"]))])
S.append(f"""
<h2 class="pb">7. C 只能站前端；C 配 C 從來沒有成功</h2>
{tags(EX, '<span class="t ok">結局趟數和 arena.csv 核對過</span>', '<span class="t once">扯掉的時間只算過一次</span>')}
<p><b>一句話：</b>C 在後端時，不管前面是 A、B 還是 D，有 {rng(c_rear_det)}% 的趟桿子被扯掉；C 在前端時，同樣的搭檔成功 {rng(c_front_suc)}%。
兩台 C 一起搬，{rng([float(ds(t, "C-C")["time_p50"]) for t in T3], 1)} 秒（中位數）就把桿子扯掉。</p>
{table(["搭檔", "C 在後端：桿子被扯掉", "C 在後端：成功", "C 在前端：桿子被扯掉", "C 在前端：成功", "每種座位的趟數"], c_rows)}
<ul>
<li>C 配 C：{t3(lambda t: n(ds(t, "C-C")["detach"]))} / {n(ds("T1", "C-C")["trips"])} 趟桿子被扯掉，時間中位數 {t3(lambda t: f2(ds(t, "C-C")["time_p50"]))} 秒，
{t3(lambda t: p0(ds(t, "C-C")["share_before_3s"]))}% 在 3 秒內。</li>
<li>A 配 B 很少扯掉（{t3(lambda t: n(ds(t, "A-B")["detach"]))} / {n(ds("T1", "A-B")["trips"])} 趟），而且發生得晚（中位數 {t3(lambda t: f1(ds(t, "A-B")["time_p50"]))} 秒）。
A 配 A 是 {t3(lambda t: n(ds(t, "A-A")["detach"]))} / {n(ds("T1", "A-A")["trips"])} 趟，發生得早（{t3(lambda t: f1(ds(t, "A-A")["time_p50"]))} 秒）；
桿子橫著出發時比較多（{t3(lambda t: p1(fc(t, "A-A", "across")["detach_share"]))}% 對 {t3(lambda t: p1(fc(t, "A-A", "along")["detach_share"]))}%）。</li>
<li>B 配 Ryan 會帶路的腳本，桿子也常被扯掉：配 <code>R_leads</code> {t3(lambda t: p1(po(t, "B+R_leads")["detach_share"]))}%，配 <code>R_insists</code>
{t3(lambda t: p1(po(t, "B+R_insists")["detach_share"]))}%（A 是 {t3(lambda t: p1(po(t, "A+R_leads")["detach_share"]))}% 和 {t3(lambda t: p1(po(t, "A+R_insists")["detach_share"]))}%）。</li>
<li>紀錄上寫「<code>robot1</code> 的手腕超過上限」的有 {n(det1)} 趟，<code>robot0</code> 有 {n(det0)} 趟。但兩邊同時超過時環境只留下後面那個名字，所以這個欄位偏向 robot1，
不能用來判斷是哪一邊的手腕先撐不住。</li>
</ul>
{fig("P2_C_front_or_rear", f"圖 7-1　實際路徑，1 個障礙物的場景 {cho('P2_T1')['scene']}：A 配 C，C 在前端（左）、A 在前端（中），以及 C 配 C（右）。粉紅菱形 = 桿子被扯掉的位置。這是差別最大的場景。")}
{limits("桿子被扯掉之前，從桿子中心的路徑看不出任何突然的變化（每 0.2 秒一點，短於這個的抖動、或繞著桿子中心的轉動都看不到）。是誰拉、往哪個方向拉，要看 trace 的手腕受力。")}
{src("<code>05_failures.py</code> → <code>detach_summary.csv</code>；<code>06_front_rear.py</code> → <code>front_rear_classes.csv</code>；<code>04_pairings.py</code> → <code>pairing_outcomes.csv</code>。")}
""")

# ---- 8 early collisions
ec_rows = [[name, n(ec("T1", c)["trips"]), t3(lambda t: p1(ec(t, c)["share_of_trips"])) + "%", t3(lambda t: p0(ec(t, c)["share_of_collisions"])) + "%",
            t3(lambda t: p0(ec(t, c)["hitter_front_at_start"])) + "%"]
           for c, name in (("A-A", "A 配 A"), ("B-B", "B 配 B"), ("D-D", "D 配 D"), ("A-B", "A 配 B"), ("A-D", "A 配 D"), ("B-D", "B 配 D"))]
S.append(f"""
<h2 class="pb">8. 一開始就撞（6 秒內）：少數幾個場景，前端的 B 或 D，撞第一個障礙物</h2>
{tags(EX, ONCE)}
<p><b>一句話：</b>B、D 之間的搭檔（B 配 B、D 配 D、B 配 D）有 {t3(lambda t: rng([100 * float(ec(t, c)["share_of_trips"]) for c in ("B-B", "D-D", "B-D")]))}% 的趟在 6 秒內就撞了，A 配 A 只有 {t3(lambda t: p1(ec(t, "A-A")["share_of_trips"]))}%。1 個障礙物時這些集中在少數幾個場景，
撞的幾乎都是站前端的 B 或 D。</p>
{table(["搭檔", "每種難度的趟數", "6 秒內碰撞佔全部趟數", "佔該搭檔全部碰撞", "撞的那台出發時在前端"], ec_rows)}
<ul>
<li>1 個障礙物、A、B、D 之間的所有趟：6 秒內的碰撞共 {n(len(E1))} 次，分布在 {e1_scenes} 個場景；其中場景 {"、".join(p5_scenes)} 就有 {n(sum(p5_counts))} 次
（{"、".join(str(x) for x in p5_counts)}）。撞的是：前端的 D {n(e1_hit[("D", "1")])} 次、前端的 B {n(e1_hit[("B", "1")])} 次、前端的 A {n(e1_hit[("A", "1")])} 次，
其餘 {n(len(E1) - e1_hit[("D", "1")] - e1_hit[("B", "1")] - e1_hit[("A", "1")])} 次是桿子橫著出發的場景。</li>
<li>4、8 個障礙物：{n(early_all("T4")[0])} 次（{early_all("T4")[1]} 個場景）和 {n(early_all("T8")[0])} 次（{early_all("T8")[1]} 個場景）。</li>
</ul>
{fig("P5_early_collisions", "圖 8-1　實際路徑，1 個障礙物：6 秒內碰撞最多的四個場景，起點附近放大（寬 6 m、高 4.2 m）。橘色 = 6 秒內撞到的趟，灰色 = 同一場景其他趟的抽樣。每張小圖的標題寫了是誰撞的。")}
{limits("6 秒這條線取自先前摘要裡的「前 2 到 6 秒」；換一條線，比例會變，但「集中在少數場景」不會變。這和第 2 節是同一件事，只是發生在第一個障礙物離直線很近的場景。")}
{src("<code>05_failures.py</code> → <code>early_collisions.csv</code>、<code>failures.csv</code>；<code>13_figs_paths.py</code> → <code>path_fig_choices.csv</code>。")}
""")

# ---- 9 sides
s_rows = []
for pr, o in (("A-B", "B"), ("A-D", "D")):
    for t in T3:
        r = scf(t, pr)
        s_rows.append([f"<b>A 配 {o}</b>" if t == "T1" else "", t[1], n(r["differ_n"]), n(r["differ_passed"]), f"{p1(r['differ_took_first_own_side'])}%",
                       f"{p1(r['differ_front_first_took_front'])}%（{n(r['differ_front_first_n'])}）", f"{p1(r['differ_front_second_took_front'])}%（{n(r['differ_front_second_n'])}）",
                       f"{p1(r['differ_success'])}% / {p1(r['agree_success'])}%"])
sAB = lambda t: scf(t, "A-B")
S.append(f"""
<h2 class="pb">9. 走障礙物的哪一邊：混合搭檔多半走 B（或 D）自己那一邊</h2>
{tags(EX, '<span class="t ok">「走哪一邊」的判定規則重算過，和 arena_sides.csv 的 ' + str(C03["lines_equal_to_recount"]) + ' 行完全相同</span>', '<span class="t once">「誰的邊」的分析只算過一次</span>',
      '<span class="t pre">配 R_insists 走哪一邊：事先寫在 ARENA_METRICS.md</span>')}
<p><b>一句話：</b>一個 run 的「自己那一邊」= 它跟自己的複本搬時，在那個場景走的那一邊。在 A 和 B 自己那一邊不同的場景，A 配 B 只有
{t3(lambda t: p0(sAB(t)["differ_took_first_own_side"]))}% 的趟走 A 那一邊。B 在前端時 {t3(lambda t: p0(sAB(t)["differ_front_second_took_front"]))}% 走 B 那一邊；
A 在前端時也只有 {t3(lambda t: p0(sAB(t)["differ_front_first_took_front"]))}% 走 A 那一邊。換句話說，A 走了夥伴那一邊。</p>
{fig("R07_sides_whose_side", "圖 9-1　在「兩個設計自己那一邊不同」的場景裡，混合搭檔走 B（或 D）那一邊的比例。灰 = 全部，藍 = A 在前端，橘 / 粉紅 = B / D 在前端。虛線是一半。")}
{table(["搭檔", "障礙物", "兩邊不同的趟數", "其中通過了那個障礙物", "走 A 那一邊", "A 在前端：走 A 那一邊（趟數）", "B 或 D 在前端：走它那一邊（趟數）", "成功率：兩邊不同 / 兩邊相同"], s_rows)}
<ul>
<li>自己那一邊多常不同（1 個障礙物）：A 的 run 對 B 的 run {n(sAB("T1")["differ_n"])} / {n(int(sAB("T1")["differ_n"]) + int(sAB("T1")["agree_n"]))} 趟；
A 對 A {n(scf("T1", "A-A")["differ_n"])} / {n(int(scf("T1", "A-A")["differ_n"]) + int(scf("T1", "A-A")["agree_n"]))}；
B 對 B {n(scf("T1", "B-B")["differ_n"])} / {n(int(scf("T1", "B-B")["differ_n"]) + int(scf("T1", "B-B")["agree_n"]))}；
B 對 D {n(scf("T1", "B-D")["differ_n"])} / {n(int(scf("T1", "B-D")["differ_n"]) + int(scf("T1", "B-D")["agree_n"]))}。B 和 D 的 run 幾乎都選同一邊，A 的 run 彼此不同的多得多。</li>
<li>混合搭檔真的走了 A 那一邊的那些趟，成功率是 {t3(lambda t: p1(sAB(t)["differ_success_when_first_side"]))}%。</li>
<li>選比較短的那一邊嗎：A 的 run（跟自己的複本）有 {rng3("P5H")}% 的決定走短邊；B 是 {rng3("keep")}%，D 是 {rng3("PLB")}%，接近一半一半。走短邊還是長邊，和成功率幾乎無關
（A 配 B：走短邊成功 {t3(lambda t: p1(scl(t, "A-B")["success_if_shorter"]))}%，走長邊 {t3(lambda t: p1(scl(t, "A-B")["success_if_longer"]))}%）。</li>
<li>接近障礙物途中很少換邊：各種設計搭檔都在 {min(chg):.0f}–{max(chg):.0f}% 之間。</li>
<li>配 <code>R_insists</code>（它堅持走長的那一邊）：沒有任何一趟從另一邊通過。A 有 {t3(lambda t: p1(scl(t, "A+R_insists")["not_passed_share"]))}% 的趟沒通過那個障礙物，B 有
{t3(lambda t: p1(scl(t, "B+R_insists")["not_passed_share"]))}%；通過了的，A 成功 {t3(lambda t: p1(scl(t, "A+R_insists")["success_if_longer"]))}%，B 成功
{t3(lambda t: p1(scl(t, "B+R_insists")["success_if_longer"]))}%（有選擇的趟數 {t3(lambda t: n(scl(t, "A+R_insists")["trips_choice"]))}）。</li>
</ul>
{fig("P6_whose_side", f"圖 9-2　實際路徑，1 個障礙物的場景 {cho('P6_T1')['scene']}。上排：A 跟自己的複本走下面，B 跟自己的複本走上面。下排：A 配 B，A 在前端（左）和 B 在前端（右）；標題寫了多少趟走 B 那一邊。")}
{limits("「自己那一邊」只靠每個 run、每個場景的 2 趟（兩種座位）來定；這兩趟不一致的話，那個 run 在那個決定就沒有「自己那一邊」，那些趟不列入（A 配 B 有 " + t3(lambda t: n(sAB(t)["no_own_side_n"])) + " 趟）。「兩邊不同」和「兩邊相同」是不同的場景，成功率的差可能來自場景。是誰先轉向，要看 trace。")}
{src("<code>03_sides.py</code> → <code>decisions.csv</code>；<code>07_sides_analysis.py</code> → <code>sides_conflict.csv</code>、<code>sides_classes.csv</code>、<code>sides_shorter_own.csv</code>。")}
""")

# ---- 10 scenes
v_rows = [["場景", t3(lambda t: p1(vs(t)["scene"])) + "%"],
          ["哪兩個 run 配（其中：哪兩個設計配）", t3(lambda t: f"{p1(vs(t)['pair_of_runs'])}（{p1(vs(t)['of_which_pair_of_designs'])}）") + "%"],
          ["場景 × 哪兩個 run", t3(lambda t: p1(vs(t)["scene_x_pair"])) + "%"],
          ["同一場景、同樣兩台，換座位", t3(lambda t: p1(vs(t)["seat_order_within_cell"])) + "%"]]
sw_rows = [[name, n(sw("T1", c)["scene_pairs"]), t3(lambda t: p1(sw(t, c)["differ_share"])) + "%"]
           for c, name in (("A-B", "A 配 B"), ("A-A", "A 配 A"), ("B-B", "B 配 B"), ("B-D", "B 配 D"), ("A-C", "A 配 C"))]
cnt_list = lambda t, k: len(sp(t)[k].split())
S.append(f"""
<h2 class="pb">10. 場景：場景本身解釋得很少，「場景 × 搭檔」和座位才是大宗</h2>
{tags(EX, ONCE)}
<p><b>一句話：</b>14 台受測機器人之間的趟（每種難度 {n(vs("T1")["trips"])} 趟，兩個不同的 run），成功與否的變異可以這樣拆：</p>
{fig("R08_variance_split", "圖 10-1　成功 / 失敗的變異拆成幾份（%）。最右邊那一塊是「同一個場景、同樣兩台機器人，只換座位」。")}
{table(["變異來自", "1 / 4 / 8 個障礙物"], v_rows)}
<ul>
<li>最後一列不全是運氣：每一格只有兩趟（兩種座位），沒有重複，所以座位和隨機成分分不開；但單是「前端是哪個設計」就在「場景 × 設計配對」的格子裡多解釋了
{t3(lambda t: p1(vs(t)["added_by_front_design_in_those_cells"]))}%，方向見第 1 節。</li>
<li>同一場景、同樣兩台機器人，換座位後結局不同的比例：</li>
</ul>
{table(["搭檔", "「場景 × 兩台機器人」的組數（每種難度）", "換座位後結局不同"], sw_rows)}
<ul>
<li>14 台之間，各場景的成功率：最低 {t3(lambda t: p1(sp(t)["scene_success_min"]))}%，中位數 {t3(lambda t: p1(sp(t)["median"]))}%，最高 {t3(lambda t: p1(sp(t)["max"]))}%。
成功率低於 20% 的場景有 {t3(lambda t: sp(t)["scenes_below_0.2"])} 個，高於 80% 的有 {t3(lambda t: sp(t)["scenes_above_0.8"])} 個。</li>
<li>沒有任何一個場景是完全沒人成功的。A、B、D 跟自己的複本都成功的場景有 {t3(lambda t: sp(t)["every_own_copy_of_A_B_D_succeeds"])} 個；只有 A 的複本搭檔成功的有
{t3(lambda t: cnt_list(t, "only_A_own_copies_succeed"))} 個；A、B、D 的複本搭檔都不成功的有 {t3(lambda t: cnt_list(t, "no_own_copy_of_A_B_D_succeeds"))} 個
（8 個障礙物：場景 {"、".join(sp("T8")["no_own_copy_of_A_B_D_succeeds"].split())}）。</li>
<li>1 個障礙物時，「桿子出發時越順著前進方向」的場景整體越難（和成功率的相關 {sg(sf("T1", "success_among14")["abs_cos"], 2)}）；分開看，A 配 A 反而越好（{sg(sf("T1", "s_A-A")["abs_cos"], 2)}），
B 配 B（{sg(sf("T1", "s_B-B")["abs_cos"], 2)}）和 D 配 D（{sg(sf("T1", "s_D-D")["abs_cos"], 2)}）越差。這和第 1、2 節一致：桿子對著終點出發，就會有一台 B 或 D 站在前端。</li>
</ul>
{fig("R09_scene_heatmap", "圖 10-2　每個場景（一欄）、每種設計搭檔（一列）的成功率；每種難度各自由左（最容易）排到右（最難）。")}
{limits(f"這是把 0 / 1 的結局做平方和分解，只是描述，不是檢定。64 個場景算出來的相關，絕對值在 {2 / 64 ** 0.5:.2f}（2 除以場景數的平方根）以內的，都還在隨機會出現的範圍內。")}
{src("<code>08_scenes.py</code> → <code>variance_split.csv</code>、<code>scene_success.csv</code>、<code>scene_special.csv</code>、<code>scene_feature_corr.csv</code>；<code>14_key_numbers.py</code> → <code>seat_swap.csv</code>。")}
""")

# ---- 11 moves
mv = lambda a, b, m, d=1: t3(lambda t: f"{sg(pm(t, a, b, m)['diff'], d)} {ci(pm(t, a, b, m)['lo95'], pm(t, a, b, m)['hi95'], 1.0, d)}", sep="；")
spd = [float(pme(t, c, "move_speed")["p50"]) for t in T3 for c in ("A-A", "B-B", "D-D", "A-B", "A-D", "B-D")]
S.append(f"""
<h2 class="pb">11. 成功的那些趟：大家走得差不多，A 的搭檔繞得遠一點、到得晚一點</h2>
{tags('<span class="t pre">「成功趟的時間，陌生搭檔對自己人」：事先寫在 ARENA_METRICS.md 的描述項目</span>', '<span class="t ex">其餘的移動量測是探索性的</span>', ONCE)}
<p><b>一句話：</b>成功的趟裡，各種搭檔移動時的速度中位數都在 {min(spd):.2f}–{max(spd):.2f} m/s。差別不大：同樣的場景，A 配 A 比 B 配 B 多走
{t3(lambda t: f2(pm(t, "A-A", "B-B", "path_m")["diff"]))} m、晚 {t3(lambda t: f1(pm(t, "A-A", "B-B", "arrive_s")["diff"]))} 秒到終點附近；A 配 B 介於中間；B 的搭檔擦到障礙物的次數比較多。</p>
{fig("R10_success_moves", "圖 11-1　成功趟的同場景比較：點 = 平均差，線 = 95% 區間（場景重抽）。零線右邊表示前者比較大。")}
{table(["量測（成功的趟，同場景相比）", "A 配 B − A 配 A", "A 配 B − B 配 B", "A 配 A − B 配 B"],
       [["到終點 1 m 內的時間（秒）", mv("A-B", "A-A", "arrive_s"), mv("A-B", "B-B", "arrive_s"), mv("A-A", "B-B", "arrive_s")],
        ["路徑長度（m）", mv("A-B", "A-A", "path_m", 2), mv("A-B", "B-B", "path_m", 2), mv("A-A", "B-B", "path_m", 2)],
        ["行進方向的總改變量（度）", mv("A-B", "A-A", "heading_sum_deg", 0), mv("A-B", "B-B", "heading_sum_deg", 0), mv("A-A", "B-B", "heading_sum_deg", 0)],
        ["每趟擦到障礙物的次數", mv("A-B", "A-A", "touch_count", 2), mv("A-B", "B-B", "touch_count", 2), mv("A-A", "B-B", "touch_count", 2)]], "small")}
<p class="cap">每格是 1 個；4 個；8 個障礙物。比較用到的成功趟數：A 配 B {t3(lambda t: n(pme(t, "A-B", "time")["n"]))}、A 配 A {t3(lambda t: n(pme(t, "A-A", "time")["n"]))}、
B 配 B {t3(lambda t: n(pme(t, "B-B", "time")["n"]))}（某一方在某個場景沒有成功趟時，那個場景不列入）。這裡的 A 配 A、B 配 B 是兩個不同的 run，不是自己的複本。</p>
<ul>
<li>成功一趟的時間中位數（1 個障礙物）：A 配 A {f1(pme("T1", "A-A", "time")["p50"])} 秒、A 配 B {f1(pme("T1", "A-B", "time")["p50"])} 秒、B 配 B {f1(pme("T1", "B-B", "time")["p50"])} 秒；
其中到終點 1 m 內花了 {f1(pme("T1", "A-A", "arrive_s")["p50"])}、{f1(pme("T1", "A-B", "arrive_s")["p50"])}、{f1(pme("T1", "B-B", "arrive_s")["p50"])} 秒。</li>
<li>成功趟裡每趟擦到障礙物的平均次數：B 配 B {t3(lambda t: f2(pme(t, "B-B", "touch_count")["mean"]))}，A 配 B {t3(lambda t: f2(pme(t, "A-B", "touch_count")["mean"]))}，
A 配 A {t3(lambda t: f2(pme(t, "A-A", "touch_count")["mean"]))}。</li>
</ul>
{limits("只比成功的趟，每種搭檔看到的都是自己「活下來」的那些；同場景相比去掉了場景組成的差別，但去不掉場景內的篩選。底盤離障礙物多近看不到，只有桿子中心。")}
{src("<code>04_pairings.py</code> → <code>pairing_measures.csv</code>、<code>paired_moves.csv</code>。")}
""")

# ---- 12 teamwork by front
tw_rows = []
for pr, o in (("A-B", "B"), ("A-D", "D")):
    tw_rows.append([f"A 配 {o}", t3(lambda t: f"{p1(tw(t, pr, 'A in front')['fail_share'])}%"), t3(lambda t: f"{p1(tw(t, pr, f'{o} in front')['fail_share'])}%"),
                    t3(lambda t: f"{p1(tw(t, pr, 'across')['fail_share'])}%"), t3(lambda t: f"<b>{p1(tw(t, pr, 'all')['fail_share'])}%</b>"),
                    t3(lambda t: f"{n(tw(t, pr, 'A in front')['trips_both_can'])}+{n(tw(t, pr, f'{o} in front')['trips_both_can'])}+{n(tw(t, pr, 'across')['trips_both_can'])}")])
S.append(f"""
<h2 class="pb">12. 「能力還是默契」：依誰在前端拆開</h2>
{tags('<span class="t pre">合計那一欄：事先寫在 ARENA_METRICS.md 的描述項目</span>', '<span class="t ok">合計和海報的 arena_stats.json ' + str(C16["teamwork_equal"]) + ' 格完全相同</span>',
      '<span class="t ex">依前端拆開是探索性的</span>', '<span class="t once">拆開的部分只算過一次</span>')}
<p><b>一句話：</b>在「兩邊跟自己的複本都搬得成」的場景，A 配 B 仍然失敗的比例，A 在前端是 {t3(lambda t: p1(tw(t, "A-B", "A in front")["fail_share"]))}%，
B 在前端是 {t3(lambda t: p1(tw(t, "A-B", "B in front")["fail_share"]))}%。合起來的 {t3(lambda t: p1(tw(t, "A-B", "all")["fail_share"]))}% 把這個差別蓋住了。</p>
{fig("R11_teamwork_by_front", "圖 12-1　在兩邊的複本搭檔都成功的場景裡，混合搭檔失敗的比例。藍 = A 在前端，橘 / 粉紅 = B / D 在前端，灰 = 桿子橫著出發；虛線 = 合計（已公布的數字）。")}
{table(["搭檔", "A 在前端", "B 或 D 在前端", "桿子橫著出發", "合計", "趟數（前 + 後 + 橫）"], tw_rows)}
<p>對照：同設計兩個不同的 run，在這類場景的失敗比例是 A 配 A {t3(lambda t: p1(tw(t, "A-A", "all")["fail_share"]))}%、B 配 B {t3(lambda t: p1(tw(t, "B-B", "all")["fail_share"]))}%。
A 在前端時，A 配 B 並不比 A 配 A 差。混合搭檔被算成「默契失敗」的，大多是 B 在前端的那些趟，而那些主要是碰撞（第 2 節）。</p>
{limits("「兩邊都搬得成」只靠每個 run、每個場景的 2 趟複本來定；靠運氣成功一次的場景也會被算進來。")}
{src("<code>14_key_numbers.py</code> → <code>teamwork_by_front.csv</code>；合計和 <code>poster/data/arena/arena_stats.json</code> 的核對：<code>16_check_stats.py</code>。")}
""")

# ---- 13 runs and scripted partners by seat
ro = sorted([r for r in RO if r["task"] == "T1"], key=lambda r: -abs(float(r["odd_minus_siblings"] or 0)))[:9]
ro_rows = [[f"{r['design']} 配 <code>{r['partner']}</code>", "、".join(f"{a.split('=')[0].split('_')[-1]} {p0(a.split('=')[1])}%" for a in r["runs"].split()),
            f"<code>{r['odd_run']}</code>", sg(100 * float(r["odd_minus_siblings"]), 0)] for r in ro]
SP_CL = [("A+R_leads", "A 配 <code>R_leads</code>"), ("B+R_leads", "B 配 <code>R_leads</code>"), ("A+L_firm", "A 配 <code>L_firm</code>"), ("B+L_firm", "B 配 <code>L_firm</code>"),
         ("A+R_insists", "A 配 <code>R_insists</code>"), ("B+R_insists", "B 配 <code>R_insists</code>"), ("B+R_passive", "B 配 <code>R_passive</code>"),
         ("A+LH", "A 配驗證用機器人"), ("B+LH", "B 配驗證用機器人")]
sp_rows = [[name, t3(lambda t: p0(fp(t, c)["success_first_in_front"])) + "%", t3(lambda t: p0(fp(t, c)["success_second_in_front"])) + "%",
            t3(lambda t: f"{sg(100 * float(fp(t, c)['diff_scene_mean']), 0)} {ci(fp(t, c)['lo95'], fp(t, c)['hi95'], d=0)}", sep="；"), t3(lambda t: n(fp(t, c)["trips_each"]))]
           for c, name in SP_CL]
S.append(f"""
<h2 class="pb">13. 個別 run 的異常，以及腳本夥伴「誰在前端」</h2>
{tags(EX, ONCE, '<span class="t ok">底下的趟數和 arena.csv 相同</span>')}
<h3>13.1 哪些 run 和同設計的其他 run 差很多</h3>
{fig("R12_run_oddities", "圖 13-1　1 個障礙物，同一個設計配同一種夥伴，各個訓練 run 的成功率（一點一個 run，每點 128 趟）。橘色是離其他 run 最遠的那個。列出的是差距最大的九組。")}
{table(["設計配夥伴（1 個障礙物）", "各 run 的成功率", "離群的 run", "它減其他 run 的平均（百分點）"], ro_rows)}
<p>每個 run 128 趟，一個成功率的標準誤最多是 {100 * (0.25 / 128) ** 0.5:.1f} 個百分點（成功率一半時），所以表裡 {rng([abs(100 * float(r["odd_minus_siblings"])) for r in ro])} 個百分點的差是 run 本身的差別。
不過這是從 {len(RO)} 組裡挑最大的，有些大差距本來就會出現；在別的難度或別的夥伴也重複出現的（例如 <code>P5H_s79</code> 配會跟著走的夥伴、<code>keep_s1</code> 配 D）比較可信。</p>
<h3>13.2 腳本夥伴：受測機器人在前端，還是夥伴在前端</h3>
{fig("R13_partner_by_seat", "圖 13-2　成功率。實心圓 = 受測機器人（A 藍、B 橘）在前端，空心方塊 = 夥伴在前端；同場景、只換座位。")}
{table(["搭檔", "受測機器人在前端", "夥伴在前端", "差（百分點）[95%]", "每種座位的趟數"], sp_rows, "small nw")}
<p>會自己往前推的夥伴（<code>R_leads</code>、<code>L_firm</code>、<code>R_insists</code>）在前端時，B 的成績好得多；只有配不會自己走的 <code>R_passive</code> 相反。
<code>R_leads</code> 是一個只能從前端運作的腳本：就算配 A，A 在前端時也只成功 {t3(lambda t: p0(fp(t, "A+R_leads")["success_first_in_front"]))}%。</p>
{limits("每個腳本每種座位是 4 個 run × " + t3(lambda t: along[t]) + " 個場景；區間是對場景重抽，四個 run 當成同一個設計。")}
{src("<code>09_runs.py</code> → <code>run_outliers.csv</code>；<code>06_front_rear.py</code> → <code>front_rear_paired.csv</code>。")}
""")

# ---- 14 typical failures and how scenes were picked
ch_rows = [[r["figure"], r["task"][1], r["scene"], r["rule"], r["value"]] for r in CHO if r["figure"] in ("P1_T1", "P1_T8", "P2_T1", "P3_T1", "P5_T1", "P6_T1")]
S.append(f"""
<h2 class="pb">14. 典型的失敗長什麼樣子（實際路徑）</h2>
{tags(EX, '<span class="t ok">路徑的起點、終點、點數都核對過（第 15 節）</span>')}
{fig("P4_typical_failures", "圖 14-1　上排：碰撞（8 個障礙物，B 配 B、A 配 B、A 配 A）。中排：桿子被扯掉（C 配 C、A 配 C、B 配 R_leads）。下排：超時（A 配 L_easy、B 配 R_follows、D 配驗證用機器人）。每張小圖是那種搭檔在「這種失敗最多的場景」裡的全部趟。灰色 = 障礙物，黑線 = 桿子出發時的位置，虛線圓 = 終點。")}
<p>路徑圖的場景都不是用眼睛挑的，而是照下面的規則由程式選出來，所以它們是「最清楚的例子」，用來說明前面的發現，不是用來量測。</p>
{table(["圖", "障礙物", "場景", "挑選規則（程式裡的原文）", "那個量的值"], ch_rows, "small")}
<p>這些是實際記錄下來的桿子中心路徑。看得到兩台機器人和桿子角度的回放，要等完整的 trace，會放在第二部分。</p>
""")

# ---- 15 checks
S.append(f"""
<h2 class="pb">15. 資料完整性和核對</h2>
{table(["檢查", "結果"], [
    ["紀錄檔數、sha256 和清單比對", f"{n(C02['files'])} 個檔，不符或缺少的 {C02['sha256_mismatch_or_missing']} 個"],
    ["趟數", f"{n(C02['trips'])} 趟；{C02['trips_per_file']['64']} 個檔 64 趟（跟自己的複本），{C02['trips_per_file']['128']} 個檔 128 趟"],
    ["檔頭", f"全部相同（{C02['headers_distinct']} 種）：key {C02['header'][0]}、commit <code>{C02['header'][1][:7]}</code>"],
    ["每一行結局重新計數，和 <code>arena.csv</code> 比", f"{n(C02['arena_csv_lines_equal_to_recount'])} / {n(C02['arena_csv_lines'])} 行相同"],
    ["路徑點數、起點、種子、超時長度、成功時的終點位置", "全部一致"],
    ["路徑上相鄰兩點算出的最高速度", f"{C02['max_segment_speed']} m/s（上限 0.5，多出來的是 1 mm 的四捨五入）"],
    ["最後一個事件和結局不一致", f"{C02['problems'].get('event_vs_outcome', 0)} 趟（最後一個事件是「擦到」，其中 1 趟是碰撞，所以那 1 次碰撞不知道是誰撞的）"],
    ["「走哪一邊」的規則用另一套程式重算，和 <code>arena_sides.csv</code> 比", f"{C03['lines_equal_to_recount']} / {C03['arena_sides_lines']} 行相同"],
    ["「前端」的判定，和「哪一端離終點近」這個更直接的規則比", f"{C15['front_rule_agrees_with_distance_rule']} / {C15['front_rule_scenes_along']} 個場景相同"],
    ["前端 × 後端矩陣，獨立程式重算", f"{C15['front_rear_matrix_cells_equal']} 格相同，{C15['front_rear_matrix_cells_different']} 格不同"],
    ["各設計配對的結局，和海報的 <code>arena_stats.json</code> 比", f"{C16['equal']} / {C16['design_pair_cells_compared']} 格相同"],
    ["「能力還是默契」的合計，和 <code>arena_stats.json</code> 比", f"{C16['teamwork_equal']} / {C16['teamwork_cells_compared']} 格相同"],
])}
<p><b>算過兩次的：</b>檔案完整性和所有結局計數；走哪一邊；前端 × 後端矩陣和 A 配 B 依前端的拆分（另外 orchestrator 用自己的程式也算出相同的數字）；A、B、D 依位置的碰撞率（orchestrator 確認）；
A 配 B 是誰撞的；結束時在終點 1 m 內的超時數；B 配 D 各 keep run 的停穩比例；各設計配對的結局和「能力還是默契」的合計。</p>
<p><b>只算過一次的：</b>成功趟的移動量測、超時的細分類、障礙物相對行進方向的位置和撞前的速度、桿子被扯掉的時間、A 配 B 以外的碰撞率細項、早期碰撞、「誰的邊」的分析、變異拆解和 logit、
個別 run 的異常、腳本夥伴依座位、「能力還是默契」依前端的拆分、B 對 D（第 3 節）、終點階段（第 5 節）。它們用的是同一份核對過的逐趟表，但規則本身如果寫錯，不會被抓到。</p>
<p>沒有重播或模擬任何一趟；場景只是照 runner 的函式重建出來，用來算路線和前後端。</p>
""")

# ---- 16 open questions
S.append("""
<h2>16. 路徑回答不了的事，以及第二部分要看什麼</h2>
<p>完整的 trace（桿子和兩台底盤的位置與角度、兩個座位的動作、兩邊手腕的受力、模型的輸出頭）照下面的順序看。<b>九項都已經做完，依序在第二部分的 T1 到 T9</b>：</p>
<ol>
<li><b>出發時在前端的那台，途中是不是一直在前面</b>（桿子的角度對行進方向）。如果兩台常常很快把桿子轉過來，第 1、2、8 節的「前端」就要改用途中的定義。</li>
<li><b>B 或 D 在前端、碰撞前 3 秒，兩個座位各做了什麼</b>：前面那台有沒有轉向，後面那台是不是把它往前推（手腕沿桿子方向的力）。</li>
<li><b>A 的 role 估計值</b>（它只是「訓練時的腳本夥伴的主導程度標籤」的估計）：B 在前端或後端時、成功或失敗時各是多少，和標籤已知的腳本相比如何。這是海報標題「Who leads?」要回答的。</li>
<li>早期碰撞的四個場景，從第 0 秒開始看。</li>
<li>超時的終點階段：互相拉、一台停一台不停、還是兩台都停但桿子中心在圈外。keep_s4 對 keep_s1 配 D；A、B 配 <code>L_easy</code>、<code>R_follows</code>；8 個障礙物的 A 配 A。</li>
<li>C 在後端為什麼把桿子扯掉：哪一邊的手腕先超過上限、力的方向。</li>
<li>通過障礙物之前是誰先轉向。</li>
<li>keep 的「猜夥伴下一秒會怎麼動」那個輸出頭，在前端、後端和終點階段準不準。</li>
<li>第 1、6、7 節那幾個場景的回放圖，畫出兩台底盤和桿子。</li>
</ol>
<p class="src">產生這份報告的程式：<code>arena_deep/report/make_report.py</code>（文字和表格，數字全部從 <code>arena_deep/tables/</code> 讀出）、<code>make_figs.py</code>（圖）。分析程式在 <code>arena_deep/scripts/</code>，
每支程式第一行是它的執行指令；英文的完整發現在 <code>arena_deep/FINDINGS.md</code>，核對細節在 <code>CHECKS.md</code>。</p>
""")

# =================================================================================================== second part: the traces
TF, TFC = rd("tr_front"), js("tr_front_check")
TP, TS, TCL = rd("tr_precol"), rd("tr_precol_swap"), rd("tr_pass_clearance")
TR = rd("tr_role")
ALLT = "all tasks"
tf = lambda task, pair, start, grp="all": pick(TF, task=task, pair=pair, start=start, group=grp)
tp = lambda fr, re, w, task=ALLT, grp="all": pick(TP, task=task, front=fr, rear=re, group=grp, window_s=w)
ts = lambda fr, re, task=ALLT: pick(TS, task=task, collision_front=fr, collision_rear=re)
tcl = lambda fr, re="any", task=ALLT: pick(TCL, task=task, front=fr, rear=re)
tr = lambda partner, pos, oc="all", task=ALLT: pick(TR, task=task, partner=partner, a_position=pos, outcome=oc)
W3 = ("-3..-2", "-2..-1", "-1..0")
w3 = lambda fr, re, k, d=2, sign=True: " / ".join((sg(tp(fr, re, w)[k], d) if sign else f"{float(tp(fr, re, w)[k]):.{d}f}") for w in W3)
SWW = ("[-3,-2]", "[-2,-1]", "[-1,0]")
sw3 = lambda fr, re, k, d=2, sign=True: " / ".join((sg(ts(fr, re)[k + w], d) if sign else f"{float(ts(fr, re)[k + w]):.{d}f}") for w in SWW)

S.append(f"""
<h1 class="pb">第二部分：完整軌跡（trace）</h1>
<div class="sub">第一批：14 台受測機器人彼此之間的 {n(TFC["cells"])} 個紀錄檔、{n(TFC["trips"])} 趟（含跟自己的複本）。第二批：8 個腳本夥伴配 A、B。第三批：腳本夥伴配 C、D，以及練習用和驗證用機器人配所有受測機器人。
T1、T2、T4、T7、T9 用第一批；T3 用第一、二批；T5、T6、T8 三批都用。</div>
<div class="box warn"><b>這一部分的性質</b>
<ul>
<li>trace 是把同樣的趟照原樣重播一次，途中每 0.2 秒多記一筆：桿子和兩台底盤的位置、角度、速度，兩個座位給環境的動作，兩邊手腕對桿子的力，以及模型的輸出頭。
重播不是我做的；orchestrator 已核對重播出來的每一趟和 arena 的紀錄逐字相同。我這邊另外核對了：{n(TFC["front_seat_and_outcome_equal_to_part_1"])} / {n(TFC["trips"])} 趟的結局和「出發時誰在前端」與第一部分一致。</li>
<li>這裡的九個項目<b>全部是探索性的</b>；T1 和 T3 另外由 orchestrator 用自己的程式算過第二次，T2 和 T4 到 T9 只算過一次。每個數字都由一支可以對 trace 資料夾重跑的程式算出
（<code>scripts/21_trace_front.py</code> 到 <code>28_trace_guess.py</code>，共用 <code>tracelib.py</code>），不需要第一部分的表格。</li>
<li><b>T4 到 T9 各一句：</b>早期碰撞是 B、D 握著靠近障礙物的那一端、從第 0 秒就直直開過去（T4）。B 和 D 配驗證用機器人的差別，是 D 第一次停下來時多半還在終點圈外，之後不再動（T5）。
A 配 <code>L_easy</code> 在終點附近不朝終點要求，兩台繞著走（T5）。C 在後端時一直要求轉向，自己的底盤轉過頭或桿子被拉開（T6）。A 往旁邊的要求稍微像在跟 B、D，反過來不像，差別很小（T7）。
B 猜夥伴動作的輸出頭只有前進方向準，而那一項本來就容易（T8）。</li>
<li>以下的數字除非寫明，都是三種難度合計；各難度的數字在表格檔裡。</li>
</ul></div>
""")

# ---- T1
T1ROWS = [("A-B", "A starts in front", "A 配 B，A 出發在前端"), ("A-B", "B starts in front", "A 配 B，B 出發在前端"), ("A-D", "A starts in front", "A 配 D，A 出發在前端"),
          ("A-D", "D starts in front", "A 配 D，D 出發在前端"), ("A-A", "A starts in front", "A 配 A（兩個 run）"), ("B-B", "B starts in front", "B 配 B（兩個 run）")]
t1_rows = []
for pair, start, name in T1ROWS:
    r = tf(ALLT, pair, start)
    t1_rows.append([name, n(r["trips"]), f"<b>{p1(r['ahead_share_mean'])}%</b>（{t3(lambda t: p1(tf(t, pair, start)['ahead_share_mean']))}）", p1(r["trips_ahead_90pct"]) + "%",
                    f"{p1(r['pass_ahead'])}%（{n(r['pass_trips'])}）", f"{p1(r['last_s_ahead'])}%（{n(r['last_s_trips'])}）", f"{p1(r['hit_by_reference_robot'])}%（{n(r['hit_by_robot_known'])}）"])
ef = lambda pair, start: tf(ALLT, pair, start, "early_fail")
acr = lambda pair: tf(ALLT, pair, "across (reference: A)")
S.append(f"""
<h2>T1. 出發時在前端的那台，途中是不是一直在前面？是。</h2>
{tags(EX, '<span class="t ok">算過兩次：orchestrator 用自己的程式和另一種量法（哪一台底盤離終點比較近）得到相同的結論</span>')}
<p><b>量法：</b>桿子中心移動速度在 0.10 m/s 以上的每一筆，算「桿子的方向」和「行進方向」的夾角餘弦；朝出發時在前端那台的方向大於 0.3 就算它「在前面」，小於 −0.3 算「在後面」，
中間算桿子橫著走。沒有排除任何一趟；6 秒內就失敗的趟另外列出。</p>
<p><b>一句話：</b>A 配 B 時，不管誰出發在前端，那一台在 {p0(tf(ALLT, "A-B", "B starts in front")["ahead_share_mean"])}–{p0(tf(ALLT, "A-B", "A starts in front")["ahead_share_mean"])}% 的移動時間裡都還在前面；
通過第一個障礙物時、碰撞前最後一秒也一樣。所以第一部分用「出發時的前端」得到的結果，換成「途中實際在前面」也成立。</p>
{fig("T1_stays_in_front", "圖 T1　左：桿子順著前進方向出發的趟。黑點 = 出發在前端的那台，在移動時間中仍在前面的比例（每趟的平均，右邊的數字）；藍框 = 通過第一個障礙物那一刻；橘菱形 = 碰撞前最後一秒。右：桿子橫著出發的趟，移動時間裡和碰撞前最後一秒是誰在前面。三種難度合計。")}
{table(["搭檔和出發位置", "趟數", "移動時間中仍在前面（1 / 4 / 8 個障礙物）", "九成以上時間都在前面的趟", "通過第一個障礙物時在前面（次數）", "碰撞前最後一秒在前面（碰撞數）", "撞的是出發在前端那台（機器人撞的碰撞數）"], t1_rows, "small")}
<ul>
<li><b>早期失敗（6 秒內）：</b>A 配 B、B 在前端的 {n(ef("A-B", "B starts in front")["trips"])} 趟，B 在前面 {p1(ef("A-B", "B starts in front")["ahead_share_mean"])}%；
A 在前端的 {n(ef("A-B", "A starts in front")["trips"])} 趟，A 在前面 {p1(ef("A-B", "A starts in front")["ahead_share_mean"])}%。</li>
<li><b>D 在前端時比較常被換到後面：</b>A 配 D、D 出發在前端，有 {p1(tf(ALLT, "A-D", "D starts in front")["trips_behind_1s_or_more"])}% 的趟出現連續 1 秒以上 D 在後面（A 配 B 是
{p1(tf(ALLT, "A-B", "B starts in front")["trips_behind_1s_or_more"])}%）。</li>
<li><b>桿子橫著出發（A 配 B {n(acr("A-B")["trips"])} 趟）：</b>移動時間裡 A 在前面 {p0(acr("A-B")["ahead_share_mean"])}%、B 在前面 {p0(acr("A-B")["behind_share_mean"])}%；
但在 {n(acr("A-B")["last_s_trips"])} 次碰撞的最後一秒，A 在前面只有 {p0(acr("A-B")["last_s_ahead"])}%，B 在前面 {p0(acr("A-B")["last_s_behind"])}%。A 配 D 是
{p0(acr("A-D")["last_s_ahead"])}% 對 {p0(acr("A-D")["last_s_behind"])}%。也就是說，橫著出發的趟裡，碰撞同樣集中在「B 或 D 轉到前面」的時候。</li>
<li><b>A 在前端時的碰撞有一半是後面那台撞的：</b>A 配 B、A 出發在前端，{n(tf(ALLT, "A-B", "A starts in front")["hit_by_robot_known"])} 次由機器人撞的碰撞裡，A 撞的佔
{p1(tf(ALLT, "A-B", "A starts in front")["hit_by_reference_robot"])}%，其餘是在後端的 B。</li>
</ul>
{limits("「在前面」是看桿子的方向和行進方向，門檻 0.3 和 0.10 m/s 是我定的。它說的是誰的那一端朝著行進方向，不是誰在決定方向。A 配 A 的兩台是同一個設計，「前面那台」只是座位。")}
{src("<code>scripts/21_trace_front.py</code> → <code>tables/tr_front.csv</code>、<code>tr_front_trips.csv</code>、<code>tr_front_check.json</code>。")}
""")

# ---- T2
t2_rows = []
for fr in "BD":
    c = tp(fr, "A", "-1..0")
    t2_rows += [[f"<b>{fr} 在前、A 在後</b>（{n(c['collisions'])} 次，{c['scenes']} 個場景）", "", ""],
                ["前面那台底盤離障礙物（m）", w3(fr, "A", "gap", 2, False), "—"],
                ["前面那台朝障礙物靠近的速度（m/s）", w3(fr, "A", "front_closing_speed", 2, False), "—"],
                ["要求的前進量（速度上限的倍數）", w3(fr, "A", "front_fwd", 2, False), w3(fr, "A", "rear_fwd", 2, False)],
                ["要求往「離開障礙物」那一側移動", w3(fr, "A", "front_away"), w3(fr, "A", "rear_away")],
                ["要求把前端轉離障礙物", w3(fr, "A", "front_turn_away"), w3(fr, "A", "rear_turn_away")],
                ["手腕對桿子的力，沿行進方向（N）", w3(fr, "A", "front_f_along"), w3(fr, "A", "rear_f_along")],
                ["手腕對桿子的力，離開障礙物方向（N）", w3(fr, "A", "front_f_away"), w3(fr, "A", "rear_f_away")]]
sw_rows2 = []
for fr, re in (("B", "A"), ("D", "A"), ("B", "B"), ("B", "D"), ("D", "D")):
    r = ts(fr, re)
    sw_rows2.append([f"{fr} 在前、{re} 在後", n(r["collisions_with_a_swapped_trip"]), f"{p1(r['swapped_success'])}% / {p1(r['swapped_collision'])}%",
                     sw3(fr, re, "collision_gap", 2, False) + "<br>" + sw3(fr, re, "swapped_gap", 2, False),
                     sw3(fr, re, "collision_front_closing_speed", 2, False) + "<br>" + sw3(fr, re, "swapped_front_closing_speed", 2, False),
                     sw3(fr, re, "collision_bar_yaw_rate_away") + "<br>" + sw3(fr, re, "swapped_bar_yaw_rate_away"),
                     sw3(fr, re, "collision_front_turn_away") + "<br>" + sw3(fr, re, "swapped_front_turn_away"),
                     sw3(fr, re, "collision_rear_turn_away") + "<br>" + sw3(fr, re, "swapped_rear_turn_away")])
cos_ba, cos_aa, cos_bb = tp("B", "A", "-2..-1")["cos_asked"], tp("A", "A", "-2..-1")["cos_asked"], tp("B", "B", "-2..-1")["cos_asked"]
S.append(f"""
<h2 class="pb">T2. B 或 D 在前、A 在後：碰撞前 3 秒，兩個座位各做了什麼</h2>
{tags(EX, ONCE)}
<p><b>取哪些碰撞：</b>桿子順著前進方向出發、撞到障礙物的是出發在前端那台的底盤。B 在前、A 在後有 {n(tp("B", "A", "-1..0")["collisions"])} 次（{tp("B", "A", "-1..0")["scenes"]} 個場景），
D 在前、A 在後有 {n(tp("D", "A", "-1..0")["collisions"])} 次。所有量都相對於<b>被撞的那個障礙物</b>：「離開」= 垂直於行進方向、背向障礙物的那一側。座位的「要求」是它給環境的動作換算成世界座標後的桿子速度（1 = 速度上限）。
三個數字依序是碰撞前 3–2 秒、2–1 秒、最後 1 秒的平均。</p>
<div class="box"><b>看到的事</b>
<ol>
<li><b>前面的 B（或 D）全速直直開過去，沒有要求閃。</b>B 要求的前進量是 {w3("B", "A", "front_fwd", 2, False)}，往離開障礙物那一側的要求是 {w3("B", "A", "front_away")}，
要求把前端轉離障礙物是 {w3("B", "A", "front_turn_away")}：都在零附近。底盤以 {w3("B", "A", "front_closing_speed", 2, False)} m/s 靠近障礙物。</li>
<li><b>後面的 A 跟著走，也沒有要求閃。</b>A 要求的前進量 {w3("B", "A", "rear_fwd", 2, False)}，往離開那一側 {w3("B", "A", "rear_away")}，轉離 {w3("B", "A", "rear_turn_away")}。
A 的要求裡有「往離開那一側」成分的碰撞只佔 {" / ".join(p0(tp("B", "A", w)["rear_away_positive_share"]) for w in W3)}%，和丟銅板一樣。兩台要求的速度方向很接近（夾角餘弦 {f2(cos_ba)}；
兩台 A 在自己的碰撞前是 {f2(cos_aa)}，兩台 B 是 {f2(cos_bb)}）。</li>
<li><b>手腕上看不到拉扯。</b>A 的手腕對桿子沿行進方向的力是 {w3("B", "A", "rear_f_along")} N，B 的是 {w3("B", "A", "front_f_along")} N（握把在 22 N 才會鬆開）。
A 既沒有往回拉，也沒有把 B 往前推。</li>
<li><b>後面換成 B 或 D，前面那台做的事一樣。</b>B 在前、B 在後：前面往離開那一側 {w3("B", "B", "front_away")}，轉離 {w3("B", "B", "front_turn_away")}；B 在前、D 在後：
{w3("B", "D", "front_away")} 和 {w3("B", "D", "front_turn_away")}。</li>
<li><b>同一個場景、同樣兩台、同樣的那幾秒，換成 A 站前端：桿子轉開了。</b>B 在前、A 在後的 {n(ts("B", "A")["collisions_with_a_swapped_trip"])} 次碰撞，對調座位的那一趟有 {n(ts("B", "A")["swapped_running_at_T"])} 趟在同一時刻還在跑。
那幾秒裡 A（在前）要求轉離 {sw3("B", "A", "swapped_front_turn_away")}，後面的 B 也要求轉離 {sw3("B", "A", "swapped_rear_turn_away")}，桿子以 {sw3("B", "A", "swapped_bar_yaw_rate_away")} rad/s 轉離那個障礙物
（碰撞的那一趟是 {sw3("B", "A", "collision_bar_yaw_rate_away")}）；前面底盤靠近障礙物的速度從 {sw3("B", "A", "swapped_front_closing_speed", 2, False)} m/s 一路降下來。對調後的這些趟
{p1(ts("B", "A")["swapped_success"])}% 成功、{p1(ts("B", "A")["swapped_collision"])}% 碰撞（1 / 4 / 8 個障礙物的成功率 {t3(lambda t: p0(ts("B", "A", t)["swapped_success"]))}%）。
B 在前、B 在後的碰撞，對調後（另一台 B 在前）有 {p0(ts("B", "B")["swapped_collision"])}% 還是碰撞，也沒有轉開。</li>
<li><b>通過第一個障礙物時的間距：</b>前面底盤中心離障礙物表面不到 0.45 m 的，A 在前端是 {p1(tcl("A")["front_gap_under_0.45_share"])}%（{n(tcl("A")["passes"])} 次通過），
B 是 {p1(tcl("B")["front_gap_under_0.45_share"])}%（{n(tcl("B")["passes"])}），D 是 {p1(tcl("D")["front_gap_under_0.45_share"])}%（{n(tcl("D")["passes"])}）。
中位數是 {f2(tcl("A")["front_gap_p50"])} / {f2(tcl("B")["front_gap_p50"])} / {f2(tcl("D")["front_gap_p50"])} m：B、D 平常並沒有貼得比較近，而是多了一截「直接撞上去」的尾巴。</li>
<li><b>反過來，A 在前端而撞上的少數幾趟不一樣：</b>A 在前、B 在後、A 的底盤撞上的 {n(tp("A", "B", "-1..0")["collisions"])} 次，後面 B 的手腕沿行進方向推了 {w3("A", "B", "rear_f_along")} N，
B 要求的前進量 {w3("A", "B", "rear_fwd", 2, False)} 高於 A 的 {w3("A", "B", "front_fwd", 2, False)}，A 在最後一秒要求轉離 {sg(tp("A", "B", "-1..0")["front_turn_away"], 2)}。那幾趟比較像後面那台繼續往前推。</li>
</ol></div>
{fig("T2_before_collision", "圖 T2　碰撞前 3 秒，每 0.2 秒一點的平均。實線 = 碰撞的那一趟（橘：B 在前、A 在後；粉紅：D 在前、A 在後）；虛線 = 同一場景、同樣兩台、同一時刻，對調座位（A 在前）的那一趟。上排：前面底盤離障礙物的距離、靠近它的速度、桿子轉離它的角速度。下排：前面座位、後面座位要求「轉離」的量，以及後面那台手腕沿行進方向的力（藍色點線 = A 在前、B 在後而 A 撞上的那些趟，後面的 B 在推）。")}
{table(["", "前面那台（碰撞前 3–2 / 2–1 / 1–0 秒）", "後面的 A"], t2_rows, "small")}
{table(["碰撞的那一趟", "有對調趟的碰撞數", "對調後：成功 / 碰撞", "前面底盤離障礙物 m<br><small>上：碰撞趟，下：對調趟</small>", "靠近速度 m/s", "桿子轉離 rad/s", "前面座位要求轉離", "後面座位要求轉離"], sw_rows2, "small")}
<p><b>兩位讀者提的另一種解釋：</b>「前後端的差別可能只是前面那台自己的避障（B、D 不管後面是誰都會開進障礙物），不是兩台在協調誰決定方向。」trace 支持這個解釋。
B 或 D 在前端時，碰撞前 3 秒兩個座位都沒有要求閃，後面是 A、B 還是 D 都一樣；手腕上沒有拉扯（A 在後面時沿行進方向的力，各時段平均的絕對值最大 {max(abs(float(tp(fr, "A", w)[k])) for fr in "BD" for w in W3 for k in ("rear_f_along", "front_f_along")):.2f} N）；同一場景換成 A 在前端，桿子就被轉開，而且後面的 B 也跟著轉。
在這些碰撞之前，看不到兩台機器人在爭方向。</p>
{limits("trace 分不出「A 在後面時是順著前面那台走」和「A 在後座本來就不負責避障」這兩種說法：A 在後面就是沒有要求閃，至於如果它要求了、前面那台會不會聽，沒有這樣的趟可以看。B、D 是沒看到障礙物還是看到了不閃，trace 也看不出來。每 0.2 秒才一筆，更短的動作看不到；手腕只記了力的向量，力矩只有大小。")}
{src("<code>scripts/22_trace_precollision.py</code> → <code>tables/tr_precol.csv</code>、<code>tr_precol_swap.csv</code>、<code>tr_precol_course.csv</code>、<code>tr_pass_clearance.csv</code>、<code>tr_precol_trips.csv</code>。")}
""")

# ---- T3
t3_rows = []
for partner, name in (("B", "B"), ("D", "D"), ("A", "另一台 A"), ("C", "C")):
    for pos, pname in (("rear", "A 在後端"), ("front", "A 在前端")):
        r = tr(partner, pos)
        t3_rows.append([f"<b>配 {name}</b>" if pos == "rear" else "", pname, n(r["seat_trips"]), f"<b>{f2(r['role_mean'])}</b> {ci(r['lo95'], r['hi95'], 1.0, 3)}",
                        " / ".join(f2(tr(partner, pos, "all", t)["role_mean"]) for t in T3), p0(r["share_above_0.6"]) + "%", f"{f2(r['first_2s'])} / {f2(r['s2_to_6'])} / {f2(r['last_3s'])}",
                        f"{f2(r['far_from_goal'])} / {f2(r['within_1m'])}"])
oc_rows = []
for pos, pname in (("rear", "A 在後端、B 在前端"), ("front", "A 在前端、B 在後端")):
    for oc, on in (("success", "成功"), ("collision", "碰撞"), ("timeout", "超時"), ("detach", "桿子被扯掉")):
        r = tr("B", pos, oc)
        oc_rows.append([pname if oc == "success" else "", on, n(r["seat_trips"]), f2(r["role_mean"]), f2(r["first_2s"]), f2(r["s2_to_6"]), f2(r["last_3s"])])
rr_, rf_ = lambda p: tr(p, "rear"), lambda p: tr(p, "front")
SCR = sorted({r["partner"] for r in TR if r["partner"][:2] in ("R_", "L_")}, key=lambda q: -float(rr_(q)["role_mean"]))
lab_ = lambda q: "—" if rr_(q)["partner_own_label"] in ("", "nan") else f2(rr_(q)["partner_own_label"])
sc_rows = [[f"<code>{q}</code>" if q in SCR else f"<b>{q}</b>（受測機器人）", n(rr_(q)["seat_trips"]), f"{float(rr_(q)['role_mean']):.3f} {ci(rr_(q)['lo95'], rr_(q)['hi95'], 1.0, 3)}",
            f"{float(rf_(q)['role_mean']):.3f} {ci(rf_(q)['lo95'], rf_(q)['hi95'], 1.0, 3)}", sg(float(rr_(q)["role_mean"]) - float(rf_(q)["role_mean"]), 3), lab_(q) if q in SCR else "—"]
           for q in SCR[:2] + ["B", "D"] + SCR[2:]]
seat_gap = lambda q: float(rr_(q)["role_mean"]) - float(rf_(q)["role_mean"])
S.append(f"""
<h2 class="pb">T3. A 的 role 估計值：依夥伴、依誰在前端、依結局</h2>
{tags(EX, '<span class="t ok">算過兩次：orchestrator 自己的程式得到相同的平均值（到小數第三位）</span>', '<span class="t once">這個讀數不放上海報，只留在這份報告</span>')}
<p><b>這個數字是什麼：</b>A（Ryan 最終版）的模型裡有一個輸出頭，訓練時用來估計「腳本夥伴的主導程度標籤」：被動的腳本是 0，協助型最多 0.3，主導方向的腳本是 0.6 到 1。
所以它是<b>A 對「夥伴有多大程度在決定方向」的讀數</b>，僅此而已：B、D 都不是它訓練時見過的夥伴，這裡也沒有任何證據顯示 A 照著這個讀數行動。C 的這個輸出頭恆為 0，不分析。
每一趟、每一台 A 取整趟的平均（兩台 A 的趟有兩個值）；方括號是對場景重抽的 95% 區間。</p>
<p><b>一句話：</b>在受測機器人之間，這個讀數跟著<b>座位</b>走，多過跟著夥伴走。A 在後端時，不管前面是 B、D、另一台 A 還是 C，讀數都是 {rng([float(rr_(p)["role_mean"]) for p in "BDAC"], 2)}，剛好在主導型腳本的範圍裡；
A 在前端時，後面是 B 或 D 的讀數是 {f2(rf_("B")["role_mean"])} 和 {f2(rf_("D")["role_mean"])}，落在兩個範圍之間，比後面是另一台 A（{f2(rf_("A")["role_mean"])}）和 C（{f2(rf_("C")["role_mean"])}）都低。</p>
{table(["夥伴", "A 的位置", "A 座位趟數", "整趟平均 [95%]", "1 / 4 / 8 個障礙物", "整趟平均高於 0.6 的趟", "頭 2 秒 / 2–6 秒 / 最後 3 秒", "離終點 1 m 外 / 1 m 內"], t3_rows, "small")}
{fig("T3_role_estimate", "圖 T3　左：A 的 role 估計值（整趟平均），上面四列是受測機器人，下面是腳本夥伴（第二批 trace）。圓點 = A 在後端，方框 = A 在前端；黑色橫線 = 平均的 95% 區間，灰條 = 各趟的第 10 到第 90 百分位，黑色直線 = 腳本自己的標籤；黃色區域是訓練時主導型腳本的標籤範圍，藍色是被動或協助型。右上：隨出發後的時間變化（實線 = A 在後端，虛線 = A 在前端）。右中、右下：A 配 B，依那一趟的結局，對齊到結束前的秒數（括號內是趟數）。三種難度合計。")}
<ul>
<li><b>隨時間：</b>出發頭 2 秒，不管夥伴和座位，讀數都在 {rng([float(tr(p, pos)["first_2s"]) for p in "BDAC" for pos in ("front", "rear")], 2)}。A 在前端、B 在後端時，之後一路往下
（{f2(rf_("B")["first_2s"])} → {f2(rf_("B")["s2_to_6"])} → 最後 3 秒 {f2(rf_("B")["last_3s"])}）；A 在後端時維持在 {f2(rr_("B")["s2_to_6"])} 左右，接近終點才掉下來。
接近終點時每一種搭檔的讀數都會掉（終點 1 m 內 {rng([float(tr(p, pos)["within_1m"]) for p in "BDAC" for pos in ("front", "rear")], 2)}）。</li>
<li><b>讀數幾乎不會低：</b>整趟平均低於 0.3 的趟，各種搭檔和座位都只有 {rng([100 * float(tr(p, pos)["share_below_0.3"]) for p in "BDAC" for pos in ("front", "rear")])}%。A 從來沒有把 B 或 D 讀成被動的夥伴。</li>
<li><b>依結局：</b>A 在後端、B 在前端，碰撞的趟整趟平均 {f2(tr("B", "rear", "collision")["role_mean"])}、成功的趟 {f2(tr("B", "rear", "success")["role_mean"])}；但在出發後 2–6 秒兩者是
{f2(tr("B", "rear", "collision")["s2_to_6"])} 對 {f2(tr("B", "rear", "success")["s2_to_6"])}，沒有差別。整趟平均的差來自終點階段：成功的趟最後 3 秒掉到 {f2(tr("B", "rear", "success")["last_3s"])}，碰撞的趟沒有終點階段。
所以這個讀數<b>不能預告</b>哪一趟會撞。A 在前端、B 在後端：碰撞的趟 {f2(tr("B", "front", "collision")["role_mean"])}（2–6 秒 {f2(tr("B", "front", "collision")["s2_to_6"])}），成功的趟
{f2(tr("B", "front", "success")["role_mean"])}（{f2(tr("B", "front", "success")["s2_to_6"])}）；這和 T2 第 7 點一致：A 在前端而撞上的那些趟，後面的 B 推得比較多。</li>
</ul>
{table(["座位", "結局", "A 座位趟數", "整趟平均", "頭 2 秒", "2–6 秒", "最後 3 秒"], oc_rows, "small")}
<h3>放到已知的刻度上：腳本夥伴（第二批 trace）</h3>
<p>同樣的算法（依出發時 A 在前端或後端，不含自己的複本），A 配每個腳本各 {n(rr_("R_leads")["seat_trips"])} 趟。最右欄是有 role 的腳本自己的主導程度標籤（整趟平均）。</p>
{table(["夥伴", "每個位置的趟數", "A 在後端 [95%]", "A 在前端 [95%]", "後端減前端", "腳本自己的標籤"], sc_rows, "small")}
<ul>
<li><b>刻度是對的：</b>被動的 <code>R_passive</code> 讀數 {f2(rr_("R_passive")["role_mean"])} / {f2(rf_("R_passive")["role_mean"])}（後端 / 前端），跟著走的 <code>R_follows</code>
{f2(rr_("R_follows")["role_mean"])} / {f2(rf_("R_follows")["role_mean"])}，堅持自己那一邊的 <code>R_insists</code> {f2(rr_("R_insists")["role_mean"])} / {f2(rf_("R_insists")["role_mean"])}。</li>
<li><b>光是座位就會移動讀數：</b>同一個主導型腳本 <code>R_leads</code>，A 在後端時讀 {f2(rr_("R_leads")["role_mean"])}，A 在前端時讀 {f2(rf_("R_leads")["role_mean"])}，差 {f2(seat_gap("R_leads"))}。
所以 B、D 在兩個座位之間的差（{f2(seat_gap("B"))} 和 {f2(seat_gap("D"))}）有一大部分可以只是座位造成的，不一定代表 B、D 在兩個座位上做的事不同。</li>
<li><b>B、D 落在哪裡：</b>A 在後端時，B、D 的讀數（{f2(rr_("B")["role_mean"])}、{f2(rr_("D")["role_mean"])}）和 <code>R_leads</code>（{f2(rr_("R_leads")["role_mean"])}）、<code>R_insists</code>（{f2(rr_("R_insists")["role_mean"])}）在同一個位置；
A 在前端時，B、D（{f2(rf_("B")["role_mean"])}、{f2(rf_("D")["role_mean"])}）比 <code>R_leads</code>（{f2(rf_("R_leads")["role_mean"])}）低一點，和 <code>L_firm</code>（{f2(rf_("L_firm")["role_mean"])}）差不多，遠高於 <code>R_follows</code>（{f2(rf_("R_follows")["role_mean"])}）。</li>
</ul>
<p><b>怎麼讀這個讀數：</b>它是一個對座位敏感的估計值：A 在後端時，不管前面是誰，讀數都和它訓練時的主導型腳本差不多；A 在前端時，對後面的 B 或 D 的讀數落在中間。
沒有任何證據把這個讀數和 A 的動作連起來，B、D 也不是它訓練時見過的夥伴。依 orchestrator 和兩位獨立讀者的判斷，這個讀數<b>不放上海報</b>，只留在這份報告裡。這是 A 的讀數，不是對 B、D 行為的直接量測。</p>
{limits("這個輸出頭是線性讀出再過 sigmoid，對沒見過的夥伴會給出什麼沒有保證；讀數隨時間下降可能只是反映接近終點、速度變慢，而不是夥伴的角色改變。")}
{src("<code>scripts/23_trace_role.py</code> → <code>tables/tr_role.csv</code>、<code>tr_role_course.csv</code>、<code>tr_role_seats.csv</code>、<code>tr_role_by_partner.csv</code>、<code>tr_role_rows.csv</code>。")}
""")


# =================================================================================================== second part, items 4 to 9 (scripts 24 to 28, all three trace stages)
EAR, ESC, ECMP = rd("tr_early"), rd("tr_early_scenes"), rd("tr_early_compare")
GOAL, RING = rd("tr_goal"), rd("tr_goal_rings")
DET, DTR = rd("tr_detach"), rd("tr_detach_trips")
XCR, TSIDE, TFOL = rd("tr_turn_xcorr"), rd("tr_turn_side"), rd("tr_turn_follow")
GUE = [r for r in rd("tr_guess") if r["rows_taken"] == "all rows"]
ear = lambda hitter, partner="any", task=ALLT: pick(EAR, task=task, hitter=hitter, partner=partner)
HITS, OTHER = "early collision, the robot that hits", "comparison trip, the robot at the same end"
ecm = lambda which, d, task=ALLT: pick(ECMP, task=task, which=which, design_at_that_end=d)
SEC3 = ("[0,1]", "[1,2]", "[2,3]")
e3 = lambda which, d, k, dd=2, sign=False: " / ".join((sg(ecm(which, d)[k + s], dd) if sign else f"{float(ecm(which, d)[k + s]):.{dd}f}") for s in SEC3)


def end_rate(d, task):
    rr = [r for r in ESC if r["task"] == task]
    return sum(int(r[f"{d}_at_that_end_early_collisions"]) for r in rr), sum(int(r[f"{d}_at_that_end_trips"]) for r in rr)


er3 = lambda d: " / ".join(f"{100 * end_rate(d, t)[0] / end_rate(d, t)[1]:.0f}" for t in T3)
esc_top = sorted(ESC, key=lambda r: -int(r["early_collisions"]))[:6]
POSW = {"front": "前端", "rear": "後端", "across": "桿子橫放"}
esc_rows = [[f"{r['task'][1]} 個障礙物，場景 {r['scene']}", n(r["trips"]), n(r["early_collisions"]), POSW[r["that_end_is"]], f2(r["start_gap_of_that_end"]) + " m"]
            + [f"{r[d + '_at_that_end_early_collisions']} / {r[d + '_at_that_end_trips']}" for d in "ABCD"] for r in esc_top]

go = lambda robot, partner, oc="arrived", task=ALLT: pick(GOAL, task=task, robot=robot, partner=partner, outcome=oc)
rg = lambda robot, partner, ring, rows_of="first approach", oc="arrived": pick(RING, task=ALLT, robot=robot, partner=partner, outcome=oc, rows_of=rows_of, ring=ring)
RGS = ("0.75 to 1 m", "0.5 to 0.75 m", "0.35 to 0.5 m", "0.25 to 0.35 m", "inside 0.25 m")
r5 = lambda robot, partner, k: " / ".join(f"{float(rg(robot, partner, g)[k]):.2f}" for g in RGS)
VALS, PRAC = "validation robots", "practice robots"
arr_row = lambda name, robot, partner: [name, n(go(robot, partner)["seat_trips"]), p0(go(robot, partner)["success_share"]) + "%", f1(go(robot, partner)["goal_phase_s_p50"]) + " 秒",
                                        p0(go(robot, partner)["reached_0.25_share"]) + "%", f2(go(robot, partner)["first_rest_dist_p50"]) + " m", p0(go(robot, partner)["first_rest_inside_0.25_share"]) + "%"]
arr_rows = [arr_row("B 配驗證用機器人（四台合計）", "B", VALS), arr_row("D 配驗證用機器人", "D", VALS), arr_row("B 配練習用機器人（兩台合計）", "B", PRAC), arr_row("D 配練習用機器人", "D", PRAC)]
arr_rows += [arr_row(f"<code>{k}</code> 配驗證用機器人", k, VALS) for k in ("keep_s1", "keep_s2", "keep_s3", "keep_s4")]
arr_rows += [arr_row(f"B 配 <code>{v}</code>", "B", v) for v in ("GB_s50", "GB_s53", "GB_s55", "GB_s57")] + [arr_row(f"D 配 <code>{v}</code>", "D", v) for v in ("GB_s50", "GB_s53", "GB_s55", "GB_s57")]
arr_rows += [arr_row("B 配 <code>R_passive</code>（被動腳本）", "B", "R_passive"), arr_row("D 配 <code>R_passive</code>", "D", "R_passive"), arr_row("A 配 <code>R_passive</code>", "A", "R_passive"),
             arr_row("A 配 <code>L_easy</code>", "A", "L_easy"), arr_row("C 配 <code>L_easy</code>", "C", "L_easy")]
ring_rows = [[name, r5(a, b, "own_toward"), r5(a, b, "partner_toward"), r5(a, b, "bar_speed_toward_goal")] for name, a, b in (
    ("B 配驗證用機器人", "B", VALS), ("D 配驗證用機器人", "D", VALS), ("B 配 <code>R_passive</code>", "B", "R_passive"), ("D 配 <code>R_passive</code>", "D", "R_passive"),
    ("A 配 <code>R_passive</code>", "A", "R_passive"), ("A 配 <code>L_easy</code>", "A", "L_easy"), ("C 配 <code>L_easy</code>", "C", "L_easy"), ("A 配 A", "A", "A"))]
to = lambda robot, partner: go(robot, partner, "timeout")
to_row = lambda name, a, b: [name, n(to(a, b)["seat_trips"]), p0(to(a, b)["last10_bar_at_rest_share"]) + "%", f2(to(a, b)["last10_goal_dist"]) + " m",
                             f"{sg(to(a, b)['last10_own_toward'], 2)} / {sg(to(a, b)['last10_partner_toward'], 2)}", f"{f2(to(a, b)['last10_own_asked_speed'])} / {f2(to(a, b)['last10_partner_asked_speed'])}",
                             f"{f2(to(a, b)['last10_steady_own'])} / {f2(to(a, b)['last10_steady_partner'])}", f"{p0(to(a, b)['last10_steady_opposed_share'])}% / {p0(to(a, b)['last10_steady_same_way_share'])}%",
                             f2(to(a, b)["last10_bar_yaw_rate_abs"])]
to_rows = [to_row(*x) for x in (("B 配 D", "B", "D"), ("<code>keep_s4</code> 配 D", "keep_s4", "D"), ("<code>keep_s1</code> 配 D", "keep_s1", "D"), ("B 配驗證用機器人", "B", VALS), ("D 配驗證用機器人", "D", VALS),
                               ("A 配 A", "A", "A"), ("A 配 B", "A", "B"), ("A 配 <code>R_follows</code>", "A", "R_follows"), ("B 配 <code>R_follows</code>", "B", "R_follows"),
                               ("C 配 <code>L_easy</code>", "C", "L_easy"), ("A 配 <code>L_easy</code>", "A", "L_easy"))]

det = lambda f, r, task=ALLT: pick(DET, task=task, front=f, rear=r)
d3 = lambda k, d=2, mul=1.0: " / ".join(f"{mul * float(det(f, 'C')[k]):.{d}f}" for f in "ABD")
CPART = ("A", "B", "D", "GB_s50", "GB_s53", "GB_s55", "GB_s57", "GB_g31", "GP_all_s65", "L_easy", "L_firm", "R_leads", "R_follows", "R_passive", "R_insists", "R_switch_A", "R_switch_B")
cdet = lambda f, r: f"{p0(det(f, r)['share'])}%（{n(det(f, r)['torn_loose'])} / {n(det(f, r)['trips'])}）"
c_rows = [[x if x in "ABD" else f"<code>{x}</code>", cdet(x, "C"), cdet("C", x)] for x in CPART]
reason_rows = [[f"{f} 在前端、C 在後端", n(det(f, "C")["torn_loose"]), f1(det(f, "C")["time_p50"]) + " 秒", p0(det(f, "C")["rear_let_go_share"]) + "%", p0(det(f, "C")["force_over_share"]) + "%",
                p0(det(f, "C")["arm_limit_share"]) + "%", f"{f2(det(f, 'C')['last1_front_turn_abs'])} / {f2(det(f, 'C')['last1_rear_turn_abs'])}",
                f"{f2(det(f, 'C')['last1_rear_base_yaw_rate_abs'])} / {f2(det(f, 'C')['last1_bar_yaw_rate_abs'])}", f"{float(det(f, 'C')['last1_rear_twist_deg']):.0f}°",
                f"{sg(det(f, 'C')['last1_tension'])} / {sg(det(f, 'C')['other_trips_tension'])} N"] for f in "ABD"]
reason_rows += [[f"C 在前端、{r_} 在後端", n(det("C", r_)["torn_loose"]), f1(det("C", r_)["time_p50"]) + " 秒", p0(det("C", r_)["rear_let_go_share"]) + "%", p0(det("C", r_)["force_over_share"]) + "%",
                 p0(det("C", r_)["arm_limit_share"]) + "%", f"{f2(det('C', r_)['last1_front_turn_abs'])} / {f2(det('C', r_)['last1_rear_turn_abs'])}",
                 f"{f2(det('C', r_)['last1_rear_base_yaw_rate_abs'])} / {f2(det('C', r_)['last1_bar_yaw_rate_abs'])}", f"{float(det('C', r_)['last1_rear_twist_deg']):.0f}°",
                 f"{sg(det('C', r_)['last1_tension'])} / {sg(det('C', r_)['other_trips_tension'])} N"] for r_ in "ABD"]

xc = lambda f, r_: pick(XCR, task=ALLT, front=f, rear=r_)
tsd = lambda f, r_: pick(TSIDE, task=ALLT, front=f, rear=r_)
tfo = lambda f, r_: pick(TFOL, task=ALLT, front=f, rear=r_)
XP = (("B", "A"), ("D", "A"), ("A", "B"), ("A", "D"), ("A", "A"), ("B", "D"), ("D", "B"), ("B", "B"), ("D", "D"))
xc_rows = [[f"{f} 前、{r_} 後", n(xc(f, r_)["trips"]), f"{float(xc(f, r_)['lag_+0.0s']):.3f}", f"{float(xc(f, r_)['lag_+0.4s']):.3f}", f"{float(xc(f, r_)['lag_-0.4s']):.3f}",
            sg(xc(f, r_)["difference"], 3), p0(xc(f, r_)["trips_with_rear_following_more_share"]) + "%",
            f"{n(tsd(f, r_)['ask_opposite_sides'])} 趟，{p0(tsd(f, r_)['front_side_taken_share'])}%", f"{f2(tfo(f, r_)['weight_front_ask'])} / {f2(tfo(f, r_)['weight_rear_ask'])}"] for f, r_ in XP]

gu = lambda p_: pick(GUE, partner=p_)
GPART = ("A", "B", "C", "D", "GB_s50", "GB_s53", "GB_s55", "GB_s57", "GB_g31", "GP_all_s65", "L_easy", "L_firm", "R_leads", "R_follows", "R_passive", "R_insists", "R_switch_A", "R_switch_B", "all partners")
g3 = lambda p_, kind: " / ".join(f"{float(gu(p_)[part + kind]):.2f}".replace("-", "−") for part in ("forward", "left", "turn"))
gu_rows = [["全部夥伴合計" if p_ == "all partners" else (p_ if p_ in "ABCD" else f"<code>{p_}</code>"), n(gu(p_)["rows"]), g3(p_, "_corr_guess"), g3(p_, "_r2_guess"), g3(p_, "_r2_same_as_the_last_second"),
            g3(p_, "_r2_same_as_my_own_action")] for p_ in GPART]
JUMPY = ("B", "D", "GB_s50", "GB_s53", "GB_s55", "GB_s57", "GB_g31", "GP_all_s65")
RSCR = ("R_leads", "R_follows", "R_passive", "R_insists", "R_switch_A", "R_switch_B")
lo_hi = lambda vals, d=2: f"{min(vals):.{d}f} 到 {max(vals):.{d}f}".replace("-", "−")

S.append(f"""
<h2 class="pb">T4. 早期碰撞，從第 0 秒開始看</h2>
{tags(EX, ONCE)}
<p><b>量法：</b>第一批 trace 裡，6 秒內某一台底盤撞上障礙物的趟共 {n(ear("any")["early_collisions"])} 趟（分布在 {n(ear("any")["scenes"])} 個場景）。
對每一趟，看「撞上去的那一端」和「被撞的那個障礙物」，從出發後第 0–1、1–2、2–3 秒，量那一台底盤朝障礙物接近的速度、它要求的轉向、桿子實際有沒有把那一端轉開。
對照組是<b>同一個場景</b>裡沒有在 6 秒內失敗的其他趟，量同一端、同一個障礙物、同樣的秒數，依握那一端的設計分組。</p>
<p><b>一句話：</b>早期碰撞幾乎都是 B 或 D 撞的（B {n(ear("B")["early_collisions"])} 趟、D {n(ear("D")["early_collisions"])} 趟、A {n(ear("A")["early_collisions"])} 趟、C {n(ear("C")["early_collisions"])} 趟），
它們有 {p0(ear("B")["hitter_in_front_share"])}%（B）和 {p0(ear("D")["hitter_in_front_share"])}%（D）是出發時就在前端。這和 T2 是同一件事提早發生：障礙物離出發點近，握著那一端的 B 或 D 從第 0 秒就朝它直直開過去，沒有轉開。</p>
{fig("T4_early_collisions", "圖 T4　左：在每個場景最常被撞的那一端和那個障礙物上，依握那一端的設計，6 秒內撞上去的趟佔它握那一端的所有趟的比例（1 / 4 / 8 個障礙物）。中、右：出發後頭三秒，實線 = 發生早期碰撞的趟裡撞上去的那一台，虛線 = 同場景其他趟裡握同一端的機器人；顏色是設計。中：那台底盤朝障礙物接近的速度。右：桿子把那一端轉離障礙物的角速度（正 = 轉開）。")}
<ul>
<li><b>握那一端的是誰，結果差很多：</b>在最常出事的那一端，B 握的時候有 {er3("B")}% 的趟在 6 秒內撞上那個障礙物，D 是 {er3("D")}%，A 只有 {er3("A")}%，C 是 {er3("C")}%（1 / 4 / 8 個障礙物）。</li>
<li><b>撞上去的趟：</b>B 那台底盤朝障礙物接近的速度在頭三秒是 {e3(HITS, "B", "front_closing_speed")} m/s，一路加速；它要求的轉向（正 = 把自己那端轉開）是 {e3(HITS, "B", "front_turn_away", 2, True)}，
桿子實際的轉動是 {e3(HITS, "B", "bar_yaw_rate_away", 2, True)} rad/s，也就是沒有轉開。D 一樣（{e3(HITS, "D", "front_closing_speed")} m/s；桿子 {e3(HITS, "D", "bar_yaw_rate_away", 2, True)} rad/s）。</li>
<li><b>同場景沒出事的趟：</b>握同一端的如果是 A，頭一秒就要求把那一端轉開（{e3(OTHER, "A", "front_turn_away", 2, True)}），桿子實際轉開 {e3(OTHER, "A", "bar_yaw_rate_away", 2, True)} rad/s，
接近速度維持在 {e3(OTHER, "A", "front_closing_speed")} m/s。握同一端的 B 在沒出事的趟裡，桿子也有轉開，但比較晚、比較少（{e3(OTHER, "B", "bar_yaw_rate_away", 2, True)} rad/s）。</li>
<li><b>出發時離障礙物多近：</b>撞上去的那台底盤，出發時離那個障礙物的距離中位數是 {f2(ear("any")["start_gap_p50"])} m，撞上的時間中位數是 {f1(ear("any")["time_p50"])} 秒。
C 的早期碰撞不一樣：{p0(ear("C")["hitter_rear_share"])}% 是 C 在後端時撞的，出發時離障礙物只有 {f2(ear("C")["start_gap_p50"])} m。</li>
</ul>
{table(["場景（早期碰撞最多的六個）", "趟數", "早期碰撞", "最常被撞的那一端", "那一端出發時離障礙物", "A 握那一端：撞 / 趟", "B", "C", "D"], esc_rows, "small")}
{limits("對照的趟是依結局挑的（沒有在 6 秒內失敗），所以對照組裡的 B、D 本來就是有閃開的那些趟；這個比較說的是「撞和沒撞的趟差在哪裡」，不是因果。只用了第一批（14 台受測機器人彼此之間）。")}
{src("<code>scripts/24_trace_early.py</code> → <code>tables/tr_early.csv</code>、<code>tr_early_compare.csv</code>、<code>tr_early_scenes.csv</code>、<code>tr_early_trips.csv</code>。")}

<h2 class="pb">T5. 終點階段：到了之後誰還在要求移動、誰停下來</h2>
{tags(EX, ONCE)}
<p><b>量法：</b>「終點階段」是桿子中心第一次進到離終點 1 m 以內之後的所有紀錄；只取最後是成功或超時、而且終點階段至少 2 秒的趟（三批 trace 都用）。
每個座位「要求桿子怎麼動」是它的動作換算成的速度（佔速度上限 0.5 m/s 的比例）；「朝終點的要求」是這個速度朝終點方向的分量。
「第一次接近」是從進到 1 m 內到桿子第一次靜止（連續 1 秒速度不超過 0.05 m/s）為止。</p>
<div class="box"><b>先說一件讀動作時要知道的事：</b>Lucas 這邊的機器人（B、D、練習用和驗證用機器人）每一步的動作幾乎都打在範圍的兩端，一步正、一步負地跳；真正讓桿子移動的是一段時間的平均。
例如 B 配 D 超時的最後 10 秒，單看每一筆，兩台各自「要求」的速度平均是上限的 {f2(to("B", "D")["last10_own_asked_speed"])} 和 {f2(to("B", "D")["last10_partner_asked_speed"])}，
但桿子有 {p0(to("B", "D")["last10_bar_at_rest_share"])}% 的時間是靜止的；把動作每 2 秒平均一次，只剩 {f2(to("B", "D")["last10_steady_own"])} 和 {f2(to("B", "D")["last10_steady_partner"])}。
所以下面看的都是平均過的量。A 和 C 的動作是平滑的，沒有這個問題。</div>

<h3>（一）B 對 D，配驗證用和練習用機器人：差在第一次停在哪裡</h3>
{fig("T5_goal_phase", "圖 T5　左上：B、D 配驗證用機器人，第一次接近時，依離終點的距離，自己（實線）和夥伴（虛線）朝終點的要求。右上：桿子第一次靜止時離終點多遠的累積分布，直線是終點圈的邊緣（0.25 m）。左下：A、C 配腳本 L_easy，第一次接近時 A 或 C（實線）和 L_easy（虛線）朝終點的要求。右下：到了之後超時的趟，最後 10 秒桿子靜止的時間比例；條上的數字是那 10 秒裡離終點的平均距離和座位趟數。")}
{table(["搭檔", "到了的座位趟數", "其中成功", "在 1 m 內待多久（中位數）", "曾進到 0.25 m 內", "第一次靜止時離終點（中位數）", "第一次靜止就在圈內"], arr_rows, "small")}
<ul>
<li><b>B 和 D 的差別出現在第一次停下來的位置。</b>配驗證用機器人，B 第一次靜止時離終點的中位數是 {f2(go("B", VALS)["first_rest_dist_p50"])} m，{p0(go("B", VALS)["first_rest_inside_0.25_share"])}% 的趟停在圈內；
D 是 {f2(go("D", VALS)["first_rest_dist_p50"])} m，只有 {p0(go("D", VALS)["first_rest_inside_0.25_share"])}% 停在圈內（圈的半徑是 0.25 m）。在 1 m 內待的時間中位數是 {f1(go("B", VALS)["goal_phase_s_p50"])} 秒對 {f1(go("D", VALS)["goal_phase_s_p50"])} 秒。</li>
<li><b>誰先不動？兩台一起慢下來，分不出先後；但換成被動的夥伴，D 自己就停在圈外。</b>第一次接近時，在離終點 0.35–0.5 m 的地方，B 朝終點的要求是 {f2(rg("B", VALS, "0.35 to 0.5 m")["own_toward"])}、它的夥伴 {f2(rg("B", VALS, "0.35 to 0.5 m")["partner_toward"])}；
D 是 {f2(rg("D", VALS, "0.35 to 0.5 m")["own_toward"])}、它的夥伴 {f2(rg("D", VALS, "0.35 to 0.5 m")["partner_toward"])}。夥伴的要求跟著一起變小，所以從這裡看不出是誰先停。
配只會順著走的被動腳本 <code>R_passive</code> 就清楚了：D 第一次靜止的位置中位數是 {f2(go("D", "R_passive")["first_rest_dist_p50"])} m，曾進到圈內的只有 {p0(go("D", "R_passive")["reached_0.25_share"])}%；
B 是 {f2(go("B", "R_passive")["first_rest_dist_p50"])} m、{p0(go("B", "R_passive")["reached_0.25_share"])}%。也就是 D 自己在離終點還有一段距離時就不再朝終點要求了。</li>
<li><b>停下來之後就不再動。</b>超時的趟最後 10 秒：D 配驗證用機器人，桿子有 {p0(to("D", VALS)["last10_bar_at_rest_share"])}% 的時間靜止，停在離終點平均 {f2(to("D", VALS)["last10_goal_dist"])} m 的地方，
兩台朝終點的要求都接近 0（{sg(to("D", VALS)["last10_own_toward"], 2)} 和 {sg(to("D", VALS)["last10_partner_toward"], 2)}）。B 超時的那些趟也一樣（{p0(to("B", VALS)["last10_bar_at_rest_share"])}%、{f2(to("B", VALS)["last10_goal_dist"])} m），只是這種趟少得多。</li>
<li><b>手腕：</b>終點階段兩邊手腕對桿子的水平力平均是 {f1(go("B", VALS)["own_force"])} N（B）和 {f1(go("D", VALS)["own_force"])} N（D），沒有差別，也遠低於會鬆手的上限；停在圈外不是因為兩台互相拉住。</li>
<li><b>四個 keep run：</b>配驗證用機器人時四個 run 差不多（到了之後成功 {" / ".join(p0(go(k, VALS)["success_share"]) for k in ("keep_s1", "keep_s2", "keep_s3", "keep_s4"))}%，
第一次靜止的位置中位數 {" / ".join(f2(go(k, VALS)["first_rest_dist_p50"]) for k in ("keep_s1", "keep_s2", "keep_s3", "keep_s4"))} m，依序是 s1 到 s4）。
第 6 節看到某些 keep run 配 D 特別容易超時（這裡算出來 <code>keep_s4</code> 和 <code>keep_s2</code> 到了之後成功 {p0(go("keep_s4", "D")["success_share"])}% 和 {p0(go("keep_s2", "D")["success_share"])}%，<code>keep_s1</code> 是 {p0(go("keep_s1", "D")["success_share"])}%），
是配 D 才有的現象，配驗證用機器人時沒有。</li>
<li><b>例外照舊：</b>配 <code>GB_s55</code> 時反過來，D 到了之後成功 {p0(go("D", "GB_s55")["success_share"])}%，B 只有 {p0(go("B", "GB_s55")["success_share"])}%（第 3 節已經看到）。</li>
</ul>
<p class="src">這張表的「到了之後成功」和海報上的數字算法不完全一樣：這裡只算最後是成功或超時、終點階段至少 2 秒的座位趟，到了之後才碰撞或桿子被扯掉的趟不在內；海報用的是所有到過 1 m 內的趟。</p>
{table(["第一次接近，離終點 1–0.75 / 0.75–0.5 / 0.5–0.35 / 0.35–0.25 / 0.25 m 內", "自己朝終點的要求", "夥伴朝終點的要求", "桿子朝終點的速度（佔上限）"], ring_rows, "small")}

<h3>（二）A 配 L_easy：A 到了終點附近不朝終點要求</h3>
<ul>
<li>A 配 <code>L_easy</code> 到了的 {n(go("A", "L_easy")["seat_trips"])} 個座位趟裡，成功的只有 {p0(go("A", "L_easy")["success_share"])}%，曾進到圈內的 {p0(go("A", "L_easy")["reached_0.25_share"])}%；
C 配 <code>L_easy</code> 是 {p0(go("C", "L_easy")["success_share"])}% 和 {p0(go("C", "L_easy")["reached_0.25_share"])}%。</li>
<li><b>兩個座位的動作：</b>第一次接近時，A 朝終點的要求在 1–0.75 m 就只有 {f2(rg("A", "L_easy", "0.75 to 1 m")["own_toward"])}，之後是 {f2(rg("A", "L_easy", "0.5 to 0.75 m")["own_toward"])}、{f2(rg("A", "L_easy", "0.35 to 0.5 m")["own_toward"])}；
<code>L_easy</code> 這時還在朝終點要求（{f2(rg("A", "L_easy", "0.75 to 1 m")["partner_toward"])}、{f2(rg("A", "L_easy", "0.5 to 0.75 m")["partner_toward"])}、{f2(rg("A", "L_easy", "0.35 to 0.5 m")["partner_toward"])}）。
同樣的位置，C 的要求是 {f2(rg("C", "L_easy", "0.75 to 1 m")["own_toward"])}、{f2(rg("C", "L_easy", "0.5 to 0.75 m")["own_toward"])}、{f2(rg("C", "L_easy", "0.35 to 0.5 m")["own_toward"])}。</li>
<li><b>不是 A 不會停：</b>配被動的 <code>R_passive</code> 時，A 在同樣的位置朝終點的要求是 {f2(rg("A", "R_passive", "0.75 to 1 m")["own_toward"])}、{f2(rg("A", "R_passive", "0.5 to 0.75 m")["own_toward"])}、{f2(rg("A", "R_passive", "0.35 to 0.5 m")["own_toward"])}，
到了之後成功 {p0(go("A", "R_passive")["success_share"])}%。所以是配上 <code>L_easy</code> 這個夥伴時，A 在終點附近就不朝終點要求了。</li>
<li><b>超時的最後 10 秒在繞：</b>A 配 <code>L_easy</code> 超時的 {n(to("A", "L_easy")["seat_trips"])} 個座位趟，桿子只有 {p0(to("A", "L_easy")["last10_bar_at_rest_share"])}% 的時間靜止，離終點平均 {f2(to("A", "L_easy")["last10_goal_dist"])} m，
桿子自己在轉（角速度平均 {f2(to("A", "L_easy")["last10_bar_yaw_rate_abs"])} rad/s；B 配 D 的超時是 {f2(to("B", "D")["last10_bar_yaw_rate_abs"])}）；
兩台 2 秒平均的要求有 {p0(to("A", "L_easy")["last10_steady_same_way_share"])}% 的時段方向相同，但 A 朝終點的分量是 {sg(to("A", "L_easy")["last10_own_toward"], 2)}，<code>L_easy</code> 是 {sg(to("A", "L_easy")["last10_partner_toward"], 2)}。
也就是兩台一起繞著終點走，<code>L_easy</code> 有朝終點要求，A 沒有。</li>
</ul>

<h3>（三）其他搭檔的超時：停在圈外，沒有互相拉</h3>
{table(["到了之後超時的趟，最後 10 秒", "座位趟數", "桿子靜止的時間", "離終點", "朝終點的要求（自己 / 夥伴）", "每一筆的要求速度", "2 秒平均後", "2 秒平均的方向相反 / 相同的時段", "桿子角速度 (rad/s)"], to_rows, "small")}
<ul>
<li><b>B 配 D、A 配 A、A 配 B 的超時都是同一種：</b>桿子停在圈外（離終點 {lo_hi([float(to(a, b)["last10_goal_dist"]) for a, b in (("B", "D"), ("A", "A"), ("A", "B"))])} m），{lo_hi([100 * float(to(a, b)["last10_bar_at_rest_share"]) for a, b in (("B", "D"), ("A", "A"), ("A", "B"))], 0)}% 的時間靜止，
兩台朝終點的要求都接近 0。兩台 2 秒平均的要求方向相反的時段佔 {lo_hi([100 * float(to(a, b)["last10_steady_opposed_share"]) for a, b in (("B", "D"), ("A", "A"), ("A", "B"))], 0)}%，方向相同的佔 {lo_hi([100 * float(to(a, b)["last10_steady_same_way_share"]) for a, b in (("B", "D"), ("A", "A"), ("A", "B"))], 0)}%：
沒有一方一直往一邊、另一方一直往另一邊的樣子。ARENA_METRICS.md 事先猜的「沒有人決定方向或兩台繞圈」，只有配 <code>L_easy</code> 的超時像在繞圈。</li>
<li><b>配 <code>R_follows</code>：</b>桿子只有一半的時間靜止（A {p0(to("A", "R_follows")["last10_bar_at_rest_share"])}%、B {p0(to("B", "R_follows")["last10_bar_at_rest_share"])}%），離終點 {f2(to("A", "R_follows")["last10_goal_dist"])} m，在圈外慢慢動，沒有停穩。</li>
</ul>
{limits("「朝終點的要求」是很多筆的平均；單看一筆，B、D 的動作是跳動的，看不出它那一刻想做什麼。「第一次靜止」之後桿子還可能再動，所以第一次靜止在圈外不等於超時。配驗證用機器人時分不出 B、D 和夥伴誰先慢下來；說 D 自己停在圈外，根據的是配被動腳本的那 " + n(go("D", "R_passive")["seat_trips"]) + " 個座位趟。")}
{src("<code>scripts/25_trace_goal.py</code> → <code>tables/tr_goal.csv</code>、<code>tr_goal_rings.csv</code>、<code>tr_goal_seats.csv</code>、<code>tr_goal_course.csv</code>（三批 trace）。")}

<h2 class="pb">T6. C 在後端為什麼把桿子扯掉：它的底盤自己轉過頭，或被前面那台拉開</h2>
{tags(EX, ONCE)}
<p><b>量法：</b>環境的規則（<code>envs/tidycarry/env.py</code>）是：手腕的力超過 22 N 或力矩超過 3.8 N·m 持續 0.02 秒就鬆手；底盤相對於桿子轉超過 120° 也鬆手（手臂伸到底了）。
trace 沒有記下是哪一個原因，這裡從最後一筆判斷：某一邊手腕的力的峰值超過 22 N 算「力」，否則鬆手那台的底盤相對於出發時的角度轉超過 115° 算「轉過頭」。
三批 trace 裡桿子被扯掉的 {n(len(DTR))} 趟都能歸到其中一類（力 {n(sum(r["reason"] == "force" for r in DTR))} 趟，轉過頭 {n(sum(r["reason"] == "arm limit" for r in DTR))} 趟）。「拉開的力」是兩邊手腕沿桿子方向的力，正的表示兩台在把桿子往兩頭拉。</p>
<p><b>一句話：</b>C 在後端時（前面是 A、B 或 D），{d3("share", 0, 100.0)}% 的趟桿子被扯掉，鬆手的幾乎都是後面的 C（{d3("rear_let_go_share", 0, 100.0)}%）。
最後一秒 C 一直在要求轉向（轉向指令的大小 {d3("last1_rear_turn_abs")}，前面那台是 {d3("last1_front_turn_abs")}），桿子沒有跟著轉，轉的是 C 自己的底盤。
前面是 A 時，多數是 C 的底盤轉到手臂的極限（{p0(det("A", "C")["arm_limit_share"])}%）；前面是 B 或 D 時，在那之前桿子就先被拉開到超過力的上限（{p0(det("B", "C")["force_over_share"])}% 和 {p0(det("D", "C")["force_over_share"])}%）。</p>
{fig("T6_torn_loose", "圖 T6　左：桿子被扯掉的趟佔多少，依出發時誰在前端、誰在後端；顏色是鬆手的原因和鬆手的是哪一端。右上：鬆手前 3 秒，後面那台 C 的底盤相對於桿子已經轉了幾度。右下：兩邊手腕把桿子往兩頭拉的力。（三種難度合計，三批 trace）")}
{table(["出發時的位置", "扯掉的趟數", "發生時間（中位數）", "後端鬆手", "原因：力", "原因：底盤轉過頭", "最後 1 秒轉向指令（前 / 後）", "後端底盤角速度 / 桿子角速度 (rad/s)", "後端底盤已轉", "拉開的力：最後 1 秒 / 沒扯掉的趟"], reason_rows, "small")}
<ul>
<li><b>C 的底盤在轉，桿子沒有：</b>最後一秒，後面的 C 底盤的角速度是 {d3("last1_rear_base_yaw_rate_abs")} rad/s，桿子只有 {d3("last1_bar_yaw_rate_abs")} rad/s。照環境的說明，一個座位的「轉向」同時決定它要求桿子轉多快和它自己底盤轉多快；
夥伴不配合時桿子轉不動，底盤卻照轉，轉到 120° 就鬆手。</li>
<li><b>桿子被拉開：</b>前面是 B 或 D 時，最後一秒兩邊手腕把桿子往兩頭拉的力是 {sg(det("B", "C")["last1_tension"])} 和 {sg(det("D", "C")["last1_tension"])} N（沒扯掉的趟是 {sg(det("B", "C")["other_trips_tension"])} 和 {sg(det("D", "C")["other_trips_tension"])} N），
也就是後面的 C 沒跟上前面那台。照環境的說明，一個座位要求轉向時，它握桿子的那一點要多走「轉速 × 到桿子中心的距離」這一段，合起來超過速度上限就整個縮小；所以一直要求轉向的後端，往前的速度會被吃掉。
這是從規則推出來的可能解釋，trace 裡沒有直接量到。</li>
<li><b>沒被扯掉的趟也看得到：</b>C 在後端而沒被扯掉的趟裡，C 的底盤有 {d3("other_trips_rear_twist_over_60", 0, 100.0)}% 的時間相對於桿子偏了 60° 以上；前面那台是 {d3("other_trips_front_twist_over_60", 0, 100.0)}%。</li>
<li><b>C 在前端時少很多</b>（後面是 A、B、D：{" / ".join(p0(det("C", r_)["share"]) for r_ in "ABD")}%），原因也不同：後面是 A 時，{p0(det("C", "A")["force_over_share"])}% 是力超過上限，發生時間的中位數只有 {f1(det("C", "A")["time_p50"])} 秒，鬆手的是前面的 C（後端鬆手只佔 {p0(det("C", "A")["rear_let_go_share"])}%）。</li>
<li><b>C 配腳本和驗證用機器人（第三批）：</b>C 在後端時一樣常被扯掉，但 C 在前端時也常被扯掉，所以「只有後端才出事」這個不對稱只在夥伴是 A、B、D 時成立（下表）。</li>
</ul>
{table(["夥伴", "夥伴在前端、C 在後端：扯掉", "C 在前端、夥伴在後端：扯掉"], c_rows, "small")}
{limits("trace 沒有記鬆手的原因，上面的歸類是從最後一筆的峰值和底盤角度推回去的。為什麼 C 在後端時一直要求轉向、為什麼前面是 B 或 D 時桿子會被拉開，從這些量看不出來；trace 也沒有手腕力矩的方向。C 和自己的複本或另一個 C 配對時幾乎每一趟都扯掉，第一部分已經列過。")}
{src("<code>scripts/26_trace_detach.py</code> → <code>tables/tr_detach.csv</code>、<code>tr_detach_course.csv</code>、<code>tr_detach_trips.csv</code>（三批 trace）。")}

<h2 class="pb">T7. 途中是誰先改變方向</h2>
{tags(EX, ONCE)}
<p><b>量法：</b>A、B、D 之間、桿子順著路線出發的趟（第一批）。每個座位「往旁邊的要求」是它要求的速度垂直於「桿子中心到終點的直線」的分量。
對每一趟，算前端那台這一刻的要求和後端那台稍後（或稍早）的要求之間的相關，時間差從 −1 到 +1 秒。如果後端跟著前端，「後端晚一點」那一側的相關會比較高；反過來就是前端跟著後端。
兩台看到的是同樣的障礙物，所以同一刻的相關不代表誰跟誰，只有兩側的<b>差</b>才有意義。</p>
<p><b>一句話：</b>差別很小，但方向一致：不管 A 在哪個座位，是 A 往旁邊的要求比較像在跟 B 或 D，而不是反過來。B 或 D 在前端時比較明顯
（後端的 A 晚 0.4 秒的相關 {f2(xc("B", "A")["lag_+0.4s"])} 和 {f2(xc("D", "A")["lag_+0.4s"])}，反方向是 {f2(xc("B", "A")["lag_-0.4s"])} 和 {f2(xc("D", "A")["lag_-0.4s"])}；
{p0(xc("B", "A")["trips_with_rear_following_more_share"])}% 和 {p0(xc("D", "A")["trips_with_rear_following_more_share"])}% 的趟是後端跟得比較多）；A 在前端時兩側幾乎一樣，稍微偏向前端的 A 跟後端。
兩台 A、或 B 配 D，兩側對稱。</p>
{fig("T7_who_changes_first", "圖 T7　兩個座位「往旁邊的要求」的相關，依時間差。橫軸右邊 = 拿後端那台晚一點的要求來比（右邊高 = 後端跟著前端），左邊 = 拿它早一點的要求來比（左邊高 = 前端跟著後端）。括號內是趟數。三種難度合計。")}
{table(["出發時的位置（前端、後端）", "趟數", "同一刻的相關", "後端晚 0.4 秒", "後端早 0.4 秒", "±1 秒內兩側平均的差（正 = 後端跟前端）", "後端跟得較多的趟", "開頭兩台要求相反的一邊：前端那邊被採用", "桿子往旁邊的移動對兩台要求的權重（前 / 後）"], xc_rows, "small")}
<ul>
<li><b>有 A 的每一組在時間差 0 都有一個凹陷，±{f1(abs(float(xc("A", "A")["lag_of_the_peak_s"])))} 秒最高</b>（連兩台 A 也是：{f2(xc("A", "A")["lag_+0.0s"])} 對 {f2(xc("A", "A")["lag_+0.4s"])}）。
這表示兩個座位往旁邊的要求裡，有一個週期大約 {f1(2 * abs(float(xc("A", "A")["lag_of_the_peak_s"])))} 秒、彼此反向的擺動，疊在慢的共同變化上。</li>
<li><b>繞過第一個障礙物走哪一邊：</b>多數的趟，兩台開頭要求的是同一邊，最後也走那一邊。兩台開頭要求相反的趟很少（上表：{lo_hi([int(tsd(f, r_)["ask_opposite_sides"]) for f, r_ in XP], 0)} 趟），
其中 {lo_hi([100 * float(tsd(f, r_)["front_side_taken_share"]) for f, r_ in XP if int(tsd(f, r_)["ask_opposite_sides"]) >= 20], 0)}% 走的是前端那台要求的那一邊（只看至少 20 趟的組）。</li>
<li><b>桿子往旁邊的實際移動</b>（每 1 秒平均）：A 配 B 或 D 時，幾乎只跟 A 的要求一起變（權重 A {lo_hi([float(tfo("A", "B")["weight_front_ask"]), float(tfo("A", "D")["weight_front_ask"]), float(tfo("B", "A")["weight_rear_ask"]), float(tfo("D", "A")["weight_rear_ask"])])}，
B 或 D {lo_hi([float(tfo("A", "B")["weight_rear_ask"]), float(tfo("A", "D")["weight_rear_ask"]), float(tfo("B", "A")["weight_front_ask"]), float(tfo("D", "A")["weight_front_ask"])])}），不管 A 在前還是在後。
這<b>不能</b>讀成「桿子聽 A 的」：B、D 的動作是跳動的，1 秒的平均裡大部分是跳動的殘餘，對桿子沒有作用；它們穩定的那一部分如果和 A 的要求同方向，權重就會算到 A 頭上。</li>
</ul>
{limits("相關的差很小（B、D 在前端時兩側平均的差是 " + sg(xc("B", "A")["difference"], 2) + " 和 " + sg(xc("D", "A")["difference"], 2) + "，相關本身是 " + f2(xc("B", "A")["lag_+0.4s"]) + " 上下），而且 B、D 的動作跳動會把所有相關一起壓低。「跟著」只是時間上的先後，不能說是誰決定了方向：前端那台也可能只是先遇到障礙物。")}
{src("<code>scripts/27_trace_turn.py</code> → <code>tables/tr_turn_xcorr.csv</code>、<code>tr_turn_side.csv</code>、<code>tr_turn_follow.csv</code>、<code>tr_turn_trips.csv</code>（第一批 trace）。")}

<h2 class="pb">T8. B 的「猜夥伴下一秒會怎麼動」輸出頭準不準</h2>
{tags(EX, ONCE)}
<p><b>這個輸出頭是什麼：</b>B（<code>keep_s1</code> 到 <code>s4</code>）每一步會輸出一個猜測：夥伴接下來 1 秒（25 步）的平均動作（前進、往左、轉向），用 B 自己的座標表示。照錄製程式的說明，B 不會拿這個猜測來行動。
D、練習用和驗證用機器人沒有這個輸出頭。這裡把它和夥伴之後 1 秒實際的平均動作比（三批 trace，共 {n(gu("all partners")["rows"])} 筆）。
R² 是「猜測解釋了多少變異」，1 是完全猜中，0 等於只猜平均值，負的比猜平均值還差。旁邊放兩個不需要模型的猜法：「和夥伴上一秒一樣」、「和我自己上一秒的動作一樣」。</p>
<p><b>一句話：</b>前進方向猜得很準（相關 {f2(gu("all partners")["forward_corr_guess"])}），但這一項本來就容易：猜「和我自己一樣」R² 就有 {f2(gu("all partners")["forward_r2_same_as_my_own_action"])}。
往旁邊（相關 {f2(gu("all partners")["left_corr_guess"])}，R² {f2(gu("all partners")["left_r2_guess"])}）和轉向（相關 {f2(gu("all partners")["turn_corr_guess"])}，R² {f2(gu("all partners")["turn_r2_guess"])}）差得多。</p>
{fig("T8_guess_head", "圖 T8　B 的猜測（橘色圓點）和「和夥伴上一秒一樣」（灰色方框）對夥伴之後 1 秒實際動作的 R²，依夥伴、依動作的三個分量。標題括號內是全部夥伴合計的相關。小於 −1 的值畫在 −1 的位置（三角形）。")}
{table(["夥伴", "筆數", "猜測的相關（前進 / 往左 / 轉向）", "猜測的 R²", "「和夥伴上一秒一樣」的 R²", "「和我自己一樣」的 R²"], gu_rows, "small")}
<ul>
<li><b>對動作會跳的夥伴（B、D、練習用和驗證用機器人），這個輸出頭比簡單猜法好：</b>往旁邊的 R² 是 {lo_hi([float(gu(p_)["left_r2_guess"]) for p_ in JUMPY])}，「和上一秒一樣」是 {lo_hi([float(gu(p_)["left_r2_same_as_the_last_second"]) for p_ in JUMPY])}。</li>
<li><b>對動作平滑的夥伴，反而輸給「和上一秒一樣」：</b>配 A，往旁邊的 R² 是 {f2(gu("A")["left_r2_guess"])} 對 {f2(gu("A")["left_r2_same_as_the_last_second"])}；配 Ryan 的六個腳本是 {lo_hi([float(gu(p_)["left_r2_guess"]) for p_ in RSCR])} 對 {lo_hi([float(gu(p_)["left_r2_same_as_the_last_second"]) for p_ in RSCR])}。</li>
<li><b>轉向最弱：</b>R² 在大多數夥伴是 {lo_hi([float(gu(p_)["turn_r2_guess"]) for p_ in ("A", "B", "C", "D") + JUMPY[2:]])}；只有配 <code>L_easy</code>（{f2(gu("L_easy")["turn_r2_guess"])}）、<code>R_follows</code>（{f2(gu("R_follows")["turn_r2_guess"])}）、<code>R_leads</code>（{f2(gu("R_leads")["turn_r2_guess"])}）比較高。</li>
</ul>
{limits("這只說明這個輸出頭猜得準不準，不說明 B 的行為：B 不拿它來行動。目標是 1 秒的平均動作；對動作會跳的夥伴，平均之後剩下的訊號本來就小。")}
{src("<code>scripts/28_trace_guess.py</code> → <code>tables/tr_guess.csv</code>、<code>tr_guess_by_position.csv</code>（三批 trace）。")}

<h2 class="pb">T9. 回放圖：兩台底盤和桿子</h2>
{tags(EX, ONCE)}
<p>第一部分的路徑圖只有桿子中心。這裡用 trace 把兩台底盤（方塊，顏色是設計）和桿子（黑線）畫出來。場景沿用第一部分挑場景的規則（第 14 節的表），每一格是一趟：
上面三列每 2 秒畫一次，顏色越深越晚，黑框是最後的位置；最下面一列是終點附近，從進到 1 m 內開始每 4 秒畫一次。機器人固定用每個設計依名稱排的第一個 run
（A = <code>P5H_s72</code>、B = <code>keep_s1</code>、C = <code>B640x4_s26</code>、D = <code>PLB_s1</code>），最下面一列另外放 <code>keep_s4</code>；沒有依結果挑趟。</p>
{fig("T9_replay_pictures", "圖 T9　第一列：1 個障礙物、A 配 B 前後端差最多的場景（第 1 節圖 P1 的場景），左 A 在前端、右 B 在前端。第二列：8 個障礙物的同一種場景。第三列：C 在前端和在後端差最多的場景（第 7 節），左 C 在後端、右 C 在前端。第四列：keep_s4 配 D 超時最多的場景之一（第 6 節）的終點附近，左 keep_s4、右 keep_s1，配同一台 D。標題是那一趟的結局和時間。", "82%")}
<ul>
<li>第一、二列右邊：B 在前端，桿子幾乎沒有轉向就撞上障礙物（T2、T4）。左邊同一場景 A 在前端，繞過去。</li>
<li>第三列左邊：C 在後端，可以看到 C 的底盤相對於桿子轉了很大的角度，然後桿子被扯掉（T6）。</li>
<li>第四列左邊：桿子停在終點圈外不再動（T5）。</li>
</ul>
{limits("每一格只是一趟，是用來看清楚前面那些數字在說什麼，不是證據。")}
{src("<code>report/make_figs_trace2.py</code>（直接讀第一批 trace 和 <code>tables/path_fig_choices.csv</code>）。")}
""")


CSS = """
@page { size: A4; margin: 15mm 15mm 15mm 15mm; }
body { font-family: "Noto Sans CJK TC", "Noto Sans TC", sans-serif; font-size: 10pt; line-height: 1.55; color: #1a2233; }
h1 { font-size: 20pt; margin: 0 0 1mm 0; color: #14305c; } .sub { color: #56607a; margin-bottom: 3mm; }
h2 { font-size: 13.5pt; color: #14305c; border-top: 1.6pt solid #14305c; padding-top: 2mm; margin: 7mm 0 1.5mm 0; break-after: avoid; }
h3 { font-size: 11pt; margin: 4mm 0 1mm 0; break-after: avoid; }
p { margin: 1.2mm 0; } ul, ol { margin: 1mm 0 1mm 0; padding-left: 6mm; } li { margin: 0.7mm 0; }
table { border-collapse: collapse; width: 100%; margin: 2mm 0 3mm 0; font-size: 8.9pt; } tr { break-inside: avoid; } thead { display: table-header-group; }
table.small { font-size: 8.2pt; } table.nw td { white-space: nowrap; }
th { background: #e8eef8; text-align: left; padding: 1.1mm 1.5mm; border-bottom: 1pt solid #14305c; font-weight: 600; vertical-align: bottom; }
td { padding: 0.9mm 1.5mm; border-bottom: 0.4pt solid #cfd6e4; vertical-align: top; }
td small { color: #8a5a00; } code { font-family: "DejaVu Sans Mono", monospace; font-size: 8.4pt; }
.box { background: #f2f6fc; border-left: 3pt solid #2f6fd0; padding: 2.2mm 4mm; margin: 3mm 0; break-inside: avoid; }
.warn { background: #fff7e6; border-left-color: #d98a00; }
.fig { break-inside: avoid; margin: 2mm 0 3mm 0; } img { display: block; margin: 1mm auto; max-width: 100%; }
.cap { font-size: 8.5pt; color: #56607a; margin-top: 0; } .src { font-size: 8.3pt; color: #56607a; }
.pb { break-before: page; }
.tags { margin: 0 0 1.5mm 0; } .t { display: inline-block; font-size: 8.2pt; padding: 0.3mm 2mm; margin: 0 1.5mm 1mm 0; border-radius: 1.5mm; border: 0.5pt solid; }
.ex { color: #8a5a00; border-color: #d98a00; background: #fff7e6; } .pre { color: #14305c; border-color: #2f6fd0; background: #eef3fb; }
.ok { color: #1b6b3a; border-color: #3b9c5f; background: #edf7f0; } .once { color: #6a7389; border-color: #a9b1c4; background: #f4f5f8; }
"""
HTML = ('<!doctype html><html lang="zh-Hant"><head><meta charset="utf-8"><title>Arena 深入分析</title><style>' + CSS + "</style></head><body>"
        + "".join(S) + "</body></html>")
out_html = HERE / "arena_deep_report_1227.html"
out_pdf = HERE / "arena_deep_report_1227.pdf"
out_html.write_text(HTML, encoding="utf-8")
subprocess.run(["google-chrome", "--headless=new", "--no-sandbox", "--disable-gpu", "--no-pdf-header-footer",
                f"--print-to-pdf={out_pdf}", out_html.resolve().as_uri()], check=True, capture_output=True)
print(out_pdf, out_pdf.stat().st_size, "bytes")
