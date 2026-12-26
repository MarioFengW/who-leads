"""Do two runs of the same job differ? (pushed scenes have no seed, so their sensor noise is not fixed) And the part C episodes without a press."""
import final4 as f
f.init(1)
for row, b in (("push", dict(task="gen", i=3)), ("hold", dict(task="T4", i=2, ang=45))):
    print(row, [f.v4.do_job(dict(name="P3S_s72", row=row, key=1, seat=0, **b))["time"] for _ in range(3)])
import json
E = [json.loads(x) for p in sorted(f.H.glob("key1_*.jsonl")) for x in open(p)]
have = {(e["name"], e["task"], e["i"], e["seat"]) for e in E if "cond" in e}
miss = [(n, t, i, s) for n in f.POL for t in f.v4.TASKS for i in range(16) for s in (0, 1) if (n, t, i, s) not in have]
cyc = {(e["name"], e["task"], e["i"], e["seat"]): (e["outcome"], e["time"], e["t0"]) for e in E if e["row"] == "cyc"}
for x in miss: print("no press:", x, "same scene in the role-cycle row:", cyc[x])
