"""Run the three follow-up experiments of PLAN.md. Finished jobs are kept, so it can be resumed."""

from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
RAW = HERE / "results" / "raw"

ADAPTIVE_LUCAS = ("LG_W4c_s1", "LG_G2_s1")
PLAIN = "plain_stackC_24M"
P3S = ("P3S_s72", "P3S_s73", "P3S_s78", "P3S_s79")
S2IB = ("S2IB_s52", "S2IB_s53", "S2IB_s66", "S2IB_s67")
RIGID = ("B640x4_s26", "B640x4_s27")
FIRST_SEEDS = P3S[:2] + S2IB[:2]
N, N_RIGID = 32, 96


def _low_priority() -> None:
    import eval_lucas_ryan as base

    base._worker_init()
    if sys.platform == "win32":
        import ctypes

        k = ctypes.windll.kernel32
        k.GetCurrentProcess.restype = ctypes.c_void_p
        k.SetPriorityClass(ctypes.c_void_p(k.GetCurrentProcess()), 0x4000)  # below normal


def orders(lucas: str, ryan: str) -> list[tuple[str, str]]:
    return [(f"lucas:{lucas}", f"ryan:{ryan}"), (f"ryan:{ryan}", f"lucas:{lucas}")]


def jobs() -> list[dict]:
    out = []
    for task in ("T8", "T4", "T1"):
        for lucas in (*ADAPTIVE_LUCAS, PLAIN):
            ryans = (P3S + S2IB if lucas != PLAIN else FIRST_SEEDS) + RIGID
            for ryan in ryans:
                touch = task == "T1" and lucas != PLAIN and ryan in FIRST_SEEDS
                n = N_RIGID if task == "T1" and ryan in RIGID and lucas != PLAIN else N
                for a, b in orders(lucas, ryan):
                    out.append(
                        {"kind": "touch" if touch else "pair", "task": task, "a": a, "b": b, "n": n}
                    )
    for robot in [f"lucas:{x}" for x in ADAPTIVE_LUCAS] + [f"ryan:{x}" for x in RIGID]:
        for a, b in ((robot, "scripted:easy"), ("scripted:easy", robot)):
            out.append({"kind": "natural", "task": "T1", "a": a, "b": b, "n": N_RIGID})
    return out


def name(job: dict) -> str:
    return "__".join((job["kind"], job["task"], job["a"], job["b"])).replace(":", "-")


def run(job: dict) -> tuple[dict, float]:
    import harness as h

    t0 = time.time()
    intact = h.play(job["a"], job["b"], job["task"], job["n"])
    result = {"intact": [t.row() for t in intact]}
    if job["kind"] == "touch":
        traces = [t.felt for t in intact]
        mean = np.concatenate(traces).mean(axis=0)
        const = (h.constant(mean[0]), h.constant(mean[1]))
        swap = (h.replay(traces, 0, 1), h.replay(traces, 1, 1))
        lucas = 0 if job["a"].startswith("lucas") else 1
        only = {
            who: tuple(f if i == seat else None for i, f in enumerate(swap))
            for who, seat in (("lucas", lucas), ("ryan", 1 - lucas))
        }
        feels = {
            "mean_both": const,
            "swap_both": swap,
            "swap_lucas": only["lucas"],
            "swap_ryan": only["ryan"],
        }
        for cond, feel in feels.items():
            trips = h.play(job["a"], job["b"], job["task"], job["n"], feel=feel)
            result[cond] = [t.row() for t in trips]
    took = time.time() - t0
    (RAW / f"{name(job)}.json").write_text(json.dumps({**job, "trips": result}), encoding="utf-8")
    return job, took


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workers", type=int, default=10)
    args = ap.parse_args()
    RAW.mkdir(parents=True, exist_ok=True)
    todo = [j for j in jobs() if not (RAW / f"{name(j)}.json").exists()]
    todo.sort(key=lambda j: j["kind"] != "touch")  # the longest jobs first
    print(f"{len(todo)} of {len(jobs())} jobs to run", flush=True)
    t0 = time.time()
    with ProcessPoolExecutor(args.workers, initializer=_low_priority) as ex:
        futures = [ex.submit(run, j) for j in todo]
        for k, f in enumerate(as_completed(futures), 1):
            job, took = f.result()
            print(
                f"{k:3d}/{len(todo)} {time.time() - t0:6.0f}s  {took:5.0f}s  {name(job)}",
                flush=True,
            )
    print("done", flush=True)


if __name__ == "__main__":
    import harness  # noqa: F401  (adds the import paths used by the workers)

    main()
