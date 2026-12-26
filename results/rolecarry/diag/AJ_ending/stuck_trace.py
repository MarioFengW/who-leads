"""What does the policy see and do when it stops short of the goal? (Dec 24, exploratory, key 1, existing checkpoints, nothing trained.)
Replays end_eval.py's own-policy episodes and keeps, every 0.24 s once the partner has gone passive and the bar is within 1.5 m of the goal:
time, goal minus bar centre in the own base frame (m), bar speed, command (own bar frame), the actor's full input.
usage: stuck_trace.py WORKERS K/N OUT NAMES..."""
import json, multiprocessing as mp, sys, time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import end_eval as ee
ft, v4 = ee.ft, ee.v4
K = []


class Subject(ee.Subject):
    n = 0

    def act(self, view):
        a = super().act(view)
        self.n += 1
        w = np.asarray(self.scene.goal, float) - np.asarray(view.bar_pos[:2], float)
        if self.done and np.hypot(*w) < 1.5 and self.a._age == 1 and self.n % 6 < 3:
            c, s = np.cos(view.pose[2]), np.sin(view.pose[2])
            K.append(np.concatenate(((c * w[0] + s * w[1], -s * w[0] + c * w[1], float(np.hypot(*view.bar_lin_vel[:2]))), a, self.a.last_obs)))
        return a


def job(j):
    K.clear()
    e = ee.job(j)
    return e, np.array(K, np.float32)


def init():
    ee.init()
    ft.Subject = Subject


if __name__ == "__main__":
    k, m = map(int, sys.argv[2].split("/"))
    J = [x | {"variant": "own"} for x in ee.jobs(ee.ROWS, sys.argv[4:])]
    J.sort(key=lambda j: (j["task"], j["i"])); J = J[k::m]
    t0 = time.time()
    with ProcessPoolExecutor(int(sys.argv[1]), mp_context=mp.get_context("spawn"), initializer=init) as ex:
        R = list(ex.map(job, J, chunksize=4))
    np.savez_compressed(ee.HERE / f"{sys.argv[3]}_{k}.npz", meta=json.dumps([r[0] for r in R]), n=[len(r[1]) for r in R], x=np.concatenate([r[1] for r in R if len(r[1])]))
    print(len(R), "episodes", round(time.time() - t0), "s")
