"""Scorecard v3 locked selection rule (PLAN Dec 21 16:32, Option A).

Reads key3_part1.jsonl and key3_part2.jsonl and prints:
1. Per-subject table (from v3.report)
2. Per-arm summary with all 6 locked guardrails:
   - kept_detour >= 0.85
   - f2l_kept    >= 0.80
   - f2l_auth    >= 0.65
   - f2l_drop1s  <= 0.12 (of switched episodes)
   - FLF_kept    >= 0.80
   - LFL_kept    >= 0.80
3. Control comparisons (A_v3 diff vs max(0.05, 2 * max(seed_SE, pooled_bin_SE)))
4. Head-to-head S2GB (4 seeds) vs S2IB (4 seeds) and pre-registered tie-break metrics.
"""

from __future__ import annotations

import math
import statistics as st
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import v3  # noqa: E402

ARMS = {
    "W1-idle (4 seeds)": ["S2I_s40", "S2I_s41", "S2I_s56", "S2I_s57"],
    "S2G (idle+final)": ["S2G_s50", "S2G_s51"],
    "S2IB (4 seeds)": ["S2IB_s52", "S2IB_s53", "S2IB_s66", "S2IB_s67"],
    "S2GB (4 seeds)": ["S2GB_s60", "S2GB_s61", "S2GB_s64", "S2GB_s65"],
}
CONTROL = {
    "S2G (idle+final)": "W1-idle (4 seeds)",
    "S2IB (4 seeds)": "W1-idle (4 seeds)",
    "S2GB (4 seeds)": "S2G (idle+final)",
}

GUARDS = (
    ("kept_d", ">=", 0.85),
    ("f2l_kept", ">=", 0.80),
    ("f2l_auth", ">=", 0.65),
    ("f2l_drp1s", "<=", 0.12),
    ("FLF_kept", ">=", 0.80),
    ("LFL_kept", ">=", 0.80),
)


def _comp_n(r: dict) -> int:
    return 192 if r["LEAD_side"] <= r["FOLLOW_strong"] else 96


def _extract(r: dict) -> dict:
    return dict(
        A=r["A_v3"],
        LEAD=r["LEAD"],
        TAKE=r["TAKE"],
        LEAD_side=r["LEAD_side"],
        FOLLOW=r["FOLLOW_strong"],
        kept_d=r["detour_strong"]["kept"],
        f2l_kept=r["follower>leader"]["kept"],
        f2l_auth=r["follower>leader"]["auth"],
        f2l_drp1s=r["follower>leader"]["drop1s_sw1"],
        f2l_resFar=r["follower>leader"]["res_far1"] or 0.0,
        FLF_kept=r["F>L>F"]["kept"],
        FLF_succ=r["F>L>F"]["success"],
        FLF_drp1=r["F>L>F"]["drop1s_sw1"],
        LFL_kept=r["L>F>L"]["kept"],
        LFL_succ=r["L>F>L"]["success"],
        LFL_drp2=r["L>F>L"]["drop1s_sw2"],
        stop_drp1s=r["sudden_stop"]["drop1s_sw1"],
        detour_weak=r["detour_weak"]["followed"],
        detour_tap=r["detour_tap"]["followed"],
        bin_n=_comp_n(r),
    )


def summarize_arm(res: dict, names: list[str]) -> dict | None:
    xs = [_extract(res[n]) for n in names if n in res]
    if not xs:
        return None
    out: dict = {"n": len(xs), "names": [n for n in names if n in res]}
    for k in xs[0]:
        if k == "bin_n":
            continue
        vals = [x[k] for x in xs]
        out[k] = st.mean(vals)
        out[k + "_seeds"] = [round(v, 3) for v in vals]
    out["var"] = st.variance([x["A"] for x in xs]) if len(xs) > 1 else float("nan")
    out["binvar"] = sum(x["A"] * (1 - x["A"]) / x["bin_n"] for x in xs) / (len(xs) ** 2)
    fails = []
    for k, op, thr in GUARDS:
        ok = (out[k] >= thr) if op == ">=" else (out[k] <= thr)
        if not ok:
            fails.append(f"{k}={out[k]:.3f} (need {op}{thr})")
    out["guard_pass"] = len(fails) == 0
    out["guard_fails"] = fails
    return out


def compare(a: dict, b: dict) -> tuple[float, float, float, float, bool]:
    se_seed = math.sqrt(a["var"] / a["n"] + b["var"] / b["n"])
    se_bin = math.sqrt(a["binvar"] + b["binvar"])
    thr = max(0.05, 2.0 * max(se_seed, se_bin))
    diff = a["A"] - b["A"]
    return diff, se_seed, se_bin, thr, diff > thr


def main() -> None:
    paths = sys.argv[1:] or [
        str(HERE / "key3_part1.jsonl"),
        str(HERE / "key3_part2.jsonl"),
    ]
    res = v3.score_files(paths)
    v3.report(res)

    print("\n================ SCORECARD V3 LOCKED RULE (PLAN Dec 21 16:32) ================")
    sm = {arm: summarize_arm(res, ns) for arm, ns in ARMS.items()}
    for arm, s in sm.items():
        if s is None:
            continue
        print(
            f"\n{arm:20s} n={s['n']}  A_v3={s['A']:.3f} {s['A_seeds']}  "
            f"(LEAD={s['LEAD']:.3f}, TAKE={s['TAKE']:.3f}, LEAD_s={s['LEAD_side']:.3f}, FOLL={s['FOLLOW']:.3f})"
        )
        print(
            f"  Guardrails: kept_d={s['kept_d']:.3f} {s['kept_d_seeds']} | "
            f"f2l_kept={s['f2l_kept']:.3f} {s['f2l_kept_seeds']} | "
            f"f2l_auth={s['f2l_auth']:.3f} {s['f2l_auth_seeds']} | "
            f"f2l_drp1s={s['f2l_drp1s']:.3f} {s['f2l_drp1s_seeds']}"
        )
        print(
            f"              FLF_kept={s['FLF_kept']:.3f} {s['FLF_kept_seeds']} | "
            f"LFL_kept={s['LFL_kept']:.3f} {s['LFL_kept_seeds']}  -> "
            f"{'ALL 6 PASS' if s['guard_pass'] else 'FAIL: ' + '; '.join(s['guard_fails'])}"
        )
        print(
            f"  Report-only: FLF_succ={s['FLF_succ']:.3f} {s['FLF_succ_seeds']} | "
            f"LFL_succ={s['LFL_succ']:.3f} LFL_drp2={s['LFL_drp2']:.3f} {s['LFL_drp2_seeds']} | "
            f"resFar={s['f2l_resFar']:.4f} | stop_drp1s={s['stop_drp1s']:.3f} | "
            f"weak={s['detour_weak']:.3f} tap={s['detour_tap']:.3f}"
        )
        ctrl = CONTROL.get(arm)
        if ctrl and sm.get(ctrl):
            c = sm[ctrl]
            diff, ss, sb, thr, beats = compare(s, c)
            verdict = "WINS (BEATS + ALL GUARDRAILS)" if (beats and s["guard_pass"]) else (
                "BEATS A, FAILS GUARDRAIL" if beats else "no"
            )
            print(
                f"  vs {ctrl}: diff={diff:+.3f} (SE seed={ss:.3f}, bin={sb:.3f}, thr={thr:.3f}) -> {verdict}"
            )

    if sm.get("S2GB (4 seeds)") and sm.get("S2IB (4 seeds)"):
        gb, ib = sm["S2GB (4 seeds)"], sm["S2IB (4 seeds)"]
        diff, ss, sb, thr, _ = compare(gb, ib)
        print("\n--- Head-to-head: S2GB (4 seeds) vs S2IB (4 seeds) ---")
        print(
            f"A_v3 diff (GB - IB) = {diff:+.3f} (SE seed={ss:.3f}, bin={sb:.3f}, thr={thr:.3f}) -> "
            f"{'GB > IB' if diff > thr else ('IB > GB' if -diff > thr else 'WITHIN MARGIN (tie-break applies)')}"
        )
        print(
            f"Tie-break #1 (multi-switch): FLF_succ GB={gb['FLF_succ']:.3f} vs IB={ib['FLF_succ']:.3f}; "
            f"FLF_kept GB={gb['FLF_kept']:.3f} vs IB={ib['FLF_kept']:.3f}; "
            f"LFL_kept GB={gb['LFL_kept']:.3f} vs IB={ib['LFL_kept']:.3f}; "
            f"LFL_drp2 GB={gb['LFL_drp2']:.3f} vs IB={ib['LFL_drp2']:.3f}"
        )
        print(
            f"Tie-break #2 (guardrail stability): "
            f"f2l_kept GB={gb['f2l_kept_seeds']} vs IB={ib['f2l_kept_seeds']}; "
            f"f2l_drp1s GB={gb['f2l_drp1s_seeds']} vs IB={ib['f2l_drp1s_seeds']}"
        )


if __name__ == "__main__":
    main()
