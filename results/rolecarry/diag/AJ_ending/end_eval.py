"""Bigger ending test (key 1): the rows whose partner is passive in the end, on 48 instead of 16 scenes per task, same engine (v3 / v4).
  own: the policy;  geo1m: a script takes over inside the last metre once the partner has gone passive (what a cured ending could give)
  VARIANTS "lead": instead the rows whose partner leads at the end (detour_strong, L>F>L; 16 scenes per task), policy as it is
usage: end_eval.py WORKERS K/N OUT VARIANTS(comma) NAMES..."""
import json, multiprocessing as mp, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "AI_flf"))
import flf_trace as ft  # noqa: E402
import v4  # noqa: E402
N, ROWS = 48, ("follower", "leader>follower", "F>L>F")
LEAD_ROWS = ("detour_strong", "L>F>L")


class Subject(ft.Subject):
    def act(self, view):
        p = v4._S["v3"]._S["om"].HOLDER["partner"]
        r = ft.T["row"]
        self.done = r == "follower" or getattr(p, "switched_back" if r == "F>L>F" else "switched", False)
        a = self.a.act(view)
        if ft.T["variant"] == "geo1m" and self.done and np.hypot(*(np.asarray(view.bar_pos[:2]) - self.scene.goal)) < 1.0:
            if not self.last:
                bv, bw = self.geo.driver.bar_motion(view)
                self.geo.driver.v, self.geo.driver.turn, self.last = bv.copy(), bw, True
            return self.geo.act(view)
        return a


def jobs(rows, names):
    """v4.v3_jobs with N scenes per task (its first 16 are the registered ones)."""
    pk = v4.HERE / "picked_key1.json"
    big = [tuple(x) for x in json.loads((HERE / "picked48_key1.json").read_text())]
    old = pk.read_text()
    here, v4.HERE = v4.HERE, HERE / "_big"
    try:
        v4.HERE.mkdir(exist_ok=True)
        (v4.HERE / "picked_key1.json").write_text(json.dumps(big))
        J = v4.v3_jobs(list(rows), names, 1, n=N)
    finally:
        v4.HERE = here
    assert pk.read_text() == old
    for j in J:  # scene i is the same for every pool size (pick48.py checks it)
        j["v3"]["pool"] = 128 if j["row"] not in ("follower", "leader>follower") else N
    return J


def job(j):
    ft.T["row"] = j["row"]
    e = ft.job(j)
    z = np.array(e.pop("log"))
    lead, d, v = z[:, 19] > 0.5, z[:, 5], z[:, 8]  # one row per 0.2 s
    near = lead & (d < 1.0)
    return e | {"row": j["row"], "d_end": float(d[-1]), "crawl_s": 0.2 * int(np.sum(~lead & (d >= 0.25) & (d < 1.5) & (v < 0.15))),
                "lead1_s": 0.2 * int(near.sum()), "lead1_N": float(z[near, 13].mean()) if near.any() else None,
                "lead1_against": float(np.mean(np.maximum(0, -(z[near, 9] * np.sign(z[near, 11]))))) if near.any() else None}


def init():
    ft.init()
    ft.Subject = Subject


if __name__ == "__main__":
    k, m = map(int, sys.argv[2].split("/"))
    if sys.argv[4] == "lead":
        first = {(x[1], x[2]) for x in json.loads((v4.HERE / "picked_key1.json").read_text())}
        J = [x | {"variant": "own"} for x in jobs(LEAD_ROWS, sys.argv[5:]) if (x["task"], x["i"]) in first]
    else:
        J = [x | {"variant": v} for x in jobs(ROWS, sys.argv[5:]) for v in sys.argv[4].split(",")]
    J.sort(key=lambda j: (j["task"], j["i"])); J = J[k::m]
    t0 = time.time()
    with ProcessPoolExecutor(int(sys.argv[1]), mp_context=mp.get_context("spawn"), initializer=init) as ex:
        E = list(ex.map(job, J, chunksize=4))
    (HERE / f"{sys.argv[3]}_{k}.json").write_text(json.dumps(E)); print(len(E), "episodes", round(time.time() - t0), "s")
