"""The single final read on key 4 (PLAN Dec 25): episodes only, no scoring. Uses the locked v4.py / sense.py / v3.py unchanged, with more scenes.

  final4.py pick KEY                      decision scenes of the key (map only, no policy)
  final4.py run KEY K/M WORKERS [--final-read]    shard K of M, by scene; writes key{KEY}_{K}.jsonl
Key 1 is the dry run (no held-out style with a policy); key 4 needs --final-read."""
import json, multiprocessing as mp, sys, time, traceback
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

H = Path(__file__).resolve().parent
sys.path.insert(0, str(H.parent / "V4_eval"))
import v4  # noqa: E402

ARMS = {"P3S": (72, 73, 78, 79), "P5H": (72, 73, 78, 79), "S2IB": (52, 53, 66, 67)}
POL = [f"{a}_s{s}" for a, S in ARMS.items() for s in S]
N3, POOL = 48, 192  # scenes per task in the v3 rows
NK = dict(cyc=16, intent=12, open=16, sudden=12, hold=8, holdrel=8, H1=16, H2=16, H3=16)
KREF = {"cyc": ["comply", "ideal"], "intent": ["comply", "ideal"], "push": ["comply", "dodge"], "open": ["comply"], "sudden": ["comply", "key_oracle0.12", "copy0.12"],
        "hold": ["comply", "dodge"], "holdrel": ["comply", "dodge"], "H1": ["comply", "dodge", "key_oracle"], "H2": ["comply", "dodge", "key_oracle"], "H3": ["comply", "dodge", "key_oracle"]}
_K = {}


def pick(key):
    v4.init()
    import v3

    return [list(x) for x in v3._pick_decision_scenes(key, N3, POOL)]


def jobs(key):
    here, v4.HERE = v4.HERE, H  # reads picked_key{key}.json from this folder
    try:
        assert (H / f"picked_key{key}.json").exists()
        rows = [*v4.V3_ROWS, "follower_dec"]
        J = v4.v3_jobs(rows, [*POL, "comply", "B640x4_s26", "B640x4_s27"], key, n=N3)
    finally:
        v4.HERE = here
    for j in J:
        j["v3"]["pool"] = N3 if j["row"] in ("follower", "leader>follower") else POOL
    A = v4.ANGLES
    var = dict(intent=[dict(kind=k) for k in ("none", "hint", "intention", "command")], open=[dict(onset=o, ang=a) for o in (0.0, 1.0) for a in A],
               sudden=[dict(ev=e, acc=a) for e in ("rev", "side", "brake") for a in (0.25, 0.5)], hold=[dict(ang=a) for a in A], holdrel=[dict(ang=a) for a in A])
    for row, refs in KREF.items():
        names = refs if row in v4.HELD_OUT and key == 1 else [*POL, *refs]
        for name in names:
            b = dict(name=name, row=row, key=key)
            if row == "push":
                J += [b | dict(task="gen", i=i, seat=s) for i in range(len(v4.push_scenes())) for s in (0, 1)]
            else:
                J += [b | dict(task=t, i=i, seat=s) | v for t in v4.TASKS for i in range(NK[row]) for s in (0, 1) for v in var.get(row, [{}])]
    J += [dict(name=n, row="sense", key=key, task=t, i=i, seat=s) for n in POL for t in v4.TASKS for i in range(16) for s in (0, 1)]
    return J


def init(key):
    v4.init()
    import sense
    from who_leads.envs.tidycarry import scene as sc_mod

    _K.update(sense=sense, sc=sc_mod, orig=sc_mod.test_scenes, key=key)
    if key != 1:  # the generated "pushed" scenes: new post radii (their layout is a fixed grid)
        old, v4.SEED0 = v4.SEED0, 20261225
        v4._S["push"] = v4.push_scenes()
        v4.SEED0 = old


def do(j):
    try:
        if j["row"] != "sense":
            return [v4.do_job(j)]
        orig = _K["orig"]  # sense.py asks for key 1; give it this read's key
        _K["sc"].test_scenes = lambda task, n, key: orig(task, n, key=_K["key"])
        try:
            return [j | e for e in _K["sense"].job((j["name"], j["task"], j["i"], j["seat"]))]
        finally:
            _K["sc"].test_scenes = orig
    except Exception:
        return [j | dict(error=traceback.format_exc())]


if __name__ == "__main__":
    key = int(sys.argv[2])
    if key not in (1, 4) or (key == 4 and "--final-read" not in sys.argv and sys.argv[1] == "run"):
        raise SystemExit("key 1, or key 4 with --final-read")
    if sys.argv[1] == "pick":
        out = H / f"picked_key{key}.json"
        assert not out.exists()
        p = pick(key)
        out.write_text(json.dumps(p))
        raise SystemExit(f"{len(p)} decision scenes, last index per task {[max(x[2] for x in p if x[0] == k) for k in range(3)]}")
    k, m = map(int, sys.argv[3].split("/"))
    out = H / f"key{key}_{k}.jsonl"
    assert not out.exists()
    J = jobs(key)
    sc = {s: q for q, s in enumerate(sorted({(j["task"], j["i"]) for j in J}))}
    J = sorted((j for j in J if sc[j["task"], j["i"]] % m == k), key=lambda j: (j["task"], j["i"]))
    t0 = time.time()
    with ProcessPoolExecutor(int(sys.argv[4]), mp_context=mp.get_context("spawn"), initializer=init, initargs=(key,)) as ex:
        E = [e for r in ex.map(do, J, chunksize=8) for e in r]
    out.write_text("".join(json.dumps(e, default=float) + "\n" for e in E))
    print(f"{out.name}: {len(J)} jobs, {len(E)} records, {sum('error' in e for e in E)} errors, {time.time() - t0:.0f} s")
