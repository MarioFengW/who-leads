"""Where do the final-stretch arms collide more? Registered v3 rows (key 1) replayed with a trace; keeps the end and the last metre.
usage: coll_rows.py WORKERS K/N"""
import json, multiprocessing as mp, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "AI_flf"))
import flf_trace as ft  # noqa: E402
import v4  # noqa: E402
ROWS = ("follower", "leader>follower", "detour_strong", "L>F>L", "F>L>F")

def job(j):
    e = ft.job(j)
    z = np.array(e.pop("log"))
    e["row"] = j["row"]
    e["end"] = [round(float(v), 3) for v in (z[-1, 5], z[-1, 6], z[-1, 8], z[-1, 9], z[-1, 11], z[-1, 12])]  # goal distance, clearance, speed, own along, partner along, partner size
    e["lead_end"] = bool(v4._S["v3"]._S["om"].HOLDER["partner"].leading())
    n = z[z[:, 5] < 2.0]
    e["v12"] = float(n[n[:, 5] >= 1.0][:, 8].mean()) if (n[:, 5] >= 1.0).any() else None
    e["v01"] = float(n[n[:, 5] < 1.0][:, 8].mean()) if (n[:, 5] < 1.0).any() else None
    e["vfar"] = float(z[z[:, 5] >= 2.0][:, 8].mean()) if (z[:, 5] >= 2.0).any() else None
    return e

if __name__ == "__main__":
    k, m = map(int, sys.argv[2].split("/"))
    S = [f"S2IB_s{q}" for q in (52, 53, 66, 67)] + [f"S2GB_s{q}" for q in (60, 61, 64, 65)] + [f"P3S_s{q}" for q in (72, 73, 78, 79)]
    J = [x | {"variant": "own"} for x in v4.v3_jobs(list(ROWS), S, 1)]
    J.sort(key=lambda j: (j["task"], j["i"])); J = J[k::m]
    t0 = time.time()
    with ProcessPoolExecutor(int(sys.argv[1]), mp_context=mp.get_context("spawn"), initializer=ft.init) as ex:
        E = list(ex.map(job, J, chunksize=4))
    (HERE / f"rows_{k}.json").write_text(json.dumps(E)); print(len(E), "episodes", round(time.time() - t0), "s")
