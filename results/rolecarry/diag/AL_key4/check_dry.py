"""Dry run on key 1: every episode that an earlier read already has must come out the same."""
import json
from pathlib import Path
H = Path(__file__).resolve().parent; G = H.parent
rd = lambda p: [json.loads(x) for x in open(p)]  # noqa: E731
k = lambda e: tuple(str(e.get(q)) for q in ("name", "row", "task", "i", "seat", "kind", "onset", "ang", "ev", "acc", "cond", "feed"))  # noqa: E731
E = [e for f in sorted(H.glob("key1_*.jsonl")) for e in rd(f)]
print(len(E), "records, errors", sum("error" in e for e in E))
new = {k(e): e for e in E if "error" not in e}
assert len(new) == len([e for e in E if "error" not in e])
V = G / "V4_eval"
for f in ("cand_v3", "p5h_v3", "cand_keys", "p5h_keys", "cal_cyc", "cal_hold", "cal_open", "cal_sudden", "cal2_ko", "cal2_H", "../AE_opening/open48_now", "../AE_opening/open48_p5h"):
    X = [e for e in rd(V / f"{f}.jsonl") if k(e) in new]
    print(f"{f:28s} shared {len(X):5d} same outcome and time {sum((e['outcome'], round(e['time'], 2)) == (new[k(e)]['outcome'], round(new[k(e)]['time'], 2)) for e in X):5d}")
X = [e | {"row": "sense"} for e in rd(V / "cand_sense.jsonl")]
X = [e for e in X if k(e) in new]
print("part C", len(X), sum(abs(e["shift"] - new[k(e)]["shift"]) < 1e-9 and e["yielded"] == new[k(e)]["yielded"] for e in X))
Z = [e for q in range(4) for e in json.loads((G / f"AJ_ending/p5h_end_{q}.json").read_text())]
Z = [e for e in Z if k(e) in new]
print("144-scene rows", len(Z), sum((e["outcome"], round(e["time"], 2)) == (new[k(e)]["outcome"], round(new[k(e)]["time"], 2)) for e in Z))
