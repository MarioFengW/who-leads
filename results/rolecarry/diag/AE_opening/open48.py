"""The v4 opening row (B4, 135 / 180 degrees, both onsets) on 16 instead of 4 key-1 scenes per task: open48.py WORKERS OUT SUBJECTS...
Uses the locked `v4.py` unchanged; scenes 0-3 are the ones of the registered v4 row."""
import json, multiprocessing as mp, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

H = Path(__file__).resolve().parent
sys.path.insert(0, str(H.parent / "V4_eval"))
import v4  # noqa: E402

if __name__ == "__main__":
    out = H / f"{sys.argv[2]}.jsonl"
    if out.exists():
        raise SystemExit(f"{out} exists")
    J = [dict(name=s, row="open", key=1, task=t, i=i, seat=q, onset=o, ang=a)
         for t in v4.TASKS for i in range(16) for s in sys.argv[3:] for q in (0, 1) for o in (0.0, 1.0) for a in (135, 180)]
    t0 = time.time()
    with ProcessPoolExecutor(int(sys.argv[1]), mp_context=mp.get_context("spawn"), initializer=v4.init) as ex:
        E = list(ex.map(v4.do_job, J, chunksize=8))
    out.write_text("".join(json.dumps(e, default=float) + "\n" for e in E))
    print(len(E), "episodes", round(time.time() - t0), "s")
