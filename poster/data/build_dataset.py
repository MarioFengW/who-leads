"""Poster dataset: one tidy table of every evaluated pair, recounted from raw trip rows.

Reads the evaluator's raw result files (cross_eval.py JSON: meta, pairs, trips, key) and
writes poster/data/pairs.csv with one row per (file, ordered pair). Every count is taken
from the trip rows, then checked against the file's own pair summary.

Usage:  python poster/data/build_dataset.py [--scratch DIR]

The raw files are not in the repo (about 200 MB, on the laptop under
~/agent-workbench/scratch/who-leads). pairs.csv is committed so figures rebuild without them.
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import re
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
SCENARIOS = ["success", "collided", "grip_lost", "at_goal_unsettled", "wandering", "stalled_partway"]
PHASES = ["launch", "pass", "settle"]

# (source label, glob relative to the scratch root, scene key expected)
SOURCES = [
    ("exam_r1", "runs-manager/n1224-score/raw/mixed/key8_*M.json", 8),
    ("exam_r5", "runs-manager/n1224-score/raw5/mixed/key8_*M.json", 8),
    ("exam_r6", "runs-manager/n1224-score/raw6/mixed/key8_*M.json", 8),
    ("exam_stored", "t148-plan/runmgr/out/mix/key8_T[14]_*M.json", 8),
    ("exam_stored_self", "t148-plan/runmgr/out/mix/key8-self_T8_*M.json", 8),
    ("exam_r3_t8", "runs-manager/n1224-score/raw3/t8/key8_T8_*M.json", 8),
    ("confirm_key9", "t148-plan/runmgr/out/mix/key9_T1_*M.json", 9),
    ("confirm_key9_r9", "runs-manager/n1224-score/raw9/key9_T[14]_*M.json", 9),
    ("audit_r4", "runs-manager/n1224-score/raw4/audit/key5_*M.json", 5),
    ("audit_r5", "runs-manager/n1224-score/raw5/audit/key5_*M.json", 5),
    ("audit_r6", "runs-manager/n1224-score/raw6/audit/key5_*M.json", 5),
    ("map_r3", "runs-manager/n1224-score/raw3/map/map_*.json", 6),
    ("counts_r2", "runs-manager/n1224-score/raw2/counts/key8_*M.json", 8),
]

RUN_RE = re.compile(r"(V3_[A-Za-z0-9]+_[A-Za-z0-9_]+?_s(\d+))\.ck(\d+)M")


def arm_of(run: str) -> str:
    """V3_MB_keep_s3 -> keep; V3_MA_PL_B_s1 -> PL_B; V3_RP_base_s2 -> RP_base."""
    m = re.match(r"V3_(MB|MA|RP|SL|GS)_(.+)_s\d+$", run)
    if not m:
        return run
    fam, name = m.groups()
    return name if fam in ("MB", "MA") else f"{fam}_{name}"


def partner_parts(name: str) -> tuple[str, bool]:
    """s50G -> (s50, False); s50Gm -> (s50, True); all_s1m -> (all_s1, True)."""
    mirrored = name.endswith("m") and not name.endswith("25M") and not name.endswith("50M")
    base = name[:-1] if mirrored else name
    if re.fullmatch(r"s\d+G", base):
        base = base[:-1]
    return base, mirrored


def read_file(path: str, source: str, want_key: int) -> list[dict]:
    with open(path) as fh:
        d = json.load(fh)
    if not (isinstance(d, dict) and {"pairs", "trips", "key"} <= set(d)):
        return []
    assert d["key"] == want_key, (path, d["key"])
    meta = d["meta"]
    assert meta.get("rules") == "spec" and meta.get("scenes") == "spec", path
    # files with a changed condition (unequal sight, blanked input, other time limit) are not exam files
    assert not {"sight", "knockout", "time_limit"} & set(meta), (path, sorted(meta))
    fm = RUN_RE.search(os.path.basename(path))
    focal = f"{fm.group(1)}.ck{fm.group(3)}M" if fm else None
    by_pair: dict[tuple[str, str], list[dict]] = {}
    for t in d["trips"]:
        by_pair.setdefault((t["a"], t["b"]), []).append(t)
    rows = []
    for p in d["pairs"]:
        trips = by_pair[(p["a"], p["b"])]
        sc = Counter(t["scenario"] for t in trips)
        ph = Counter(t["phase"] for t in trips if t["phase"])
        assert len(trips) == p["n"], (path, p["a"], p["b"])
        assert sc["success"] == p["success"] == sum(t["outcome"] == "success" for t in trips), (path, p)
        assert set(sc) <= set(SCENARIOS), (path, set(sc))
        assert len({t["seed"] for t in trips}) == len(trips), path
        row = {
            "source": source, "file": os.path.relpath(path, args.scratch), "key": d["key"],
            "task": p["kind"], "a": p["a"], "b": p["b"], "n": p["n"], "relation": p["relation"],
        }
        row.update({s: sc.get(s, 0) for s in SCENARIOS})
        row.update({"ph_" + k: ph.get(k, 0) for k in PHASES})
        ok = [t for t in trips if t["outcome"] == "success"]
        row["turn_ok_deg"] = round(sum(t["turned_deg"] for t in ok) / len(ok), 1) if ok else ""
        row["time_ok_s"] = round(sum(t["time"] for t in ok) / len(ok), 2) if ok else ""
        # focal view (exam and audit files): which side is the robot under test
        row.update({"focal": "", "run": "", "arm": "", "seed": "", "mark": "", "partner": "", "mirrored": "", "seat": ""})
        if focal and focal in (p["a"], p["b"]):
            other = p["b"] if p["a"] == focal else p["a"]
            row["focal"] = focal
            row["run"], row["seed"], row["mark"] = fm.group(1), int(fm.group(2)), int(fm.group(3))
            row["arm"] = arm_of(fm.group(1))
            row["seat"] = 0 if p["a"] == focal else 1
            if other == focal:
                row["partner"], row["mirrored"] = "own", 0
            else:
                base, mir = partner_parts(other)
                row["partner"], row["mirrored"] = base, int(mir)
        rows.append(row)
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--scratch", default=os.path.expanduser("~/agent-workbench/scratch/who-leads"))
    ap.add_argument("--out", default=os.path.join(HERE, "pairs.csv"))
    args = ap.parse_args()
    rows, nfiles = [], Counter()
    for source, pattern, key in SOURCES:
        for path in sorted(glob.glob(os.path.join(args.scratch, pattern))):
            if path.endswith(".record.json"):
                continue
            r = read_file(path, source, key)
            if r:
                nfiles[source] += 1
                rows += r
    cols = list(rows[0])
    with open(args.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    trips = sum(r["n"] for r in rows)
    print(f"{args.out}: {len(rows)} pair rows, {trips} trips, files per source {dict(nfiles)}")
