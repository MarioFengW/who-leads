"""Scene banks: TidyCarry scenes with their route fields precomputed, for training (2D zsc-carry's
layout bank).

Computing the fields of a scene takes 0.3-1 s, as long as a short episode, so the trainer draws
scenes from a fixed bank built once and memory-mapped by every worker process.

A bank is a folder:
    scenes.json   the scenes (spec Scene JSON, list), each with meta {"bank_index", "start_cost_m",
    ...}
    index.npz     field_off (n,), n_fields (n,), decisions (n, MAX_DECISIONS) bitmask of the
    obstacles in
                  decision j's cluster (0 = no decision j), dec_cost (n, MAX_DECISIONS, 2),
                  start_cost (n,), cell, scale, grid (nx, ny)
    fields.npy    (total fields, nx, ny) uint16, metres / scale (fixed point, 5 mm)

Seeds: scene i of a bank is `scene_from_seed(task, seed0 + k, layout=...)` for increasing k,
skipping scenes with no route for the pair. Training seeds must stay below the spec's test seeds
(TEST_SEED_BASE); `build` refuses otherwise. The evaluation never uses a bank: it uses the spec's
fixed test scenes.
"""

from __future__ import annotations

import json
import multiprocessing as mp
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from who_leads.envs.tidycarry.params import Params
from who_leads.envs.tidycarry.scene import TEST_SEED_BASE, Scene, scene_from_seed
from who_leads.rolecarry.routes import CELL, FIELD_CAP, MAX_DECISIONS, RouteMap, build_routes

SCALE = 0.005  # m per stored unit
_MAX_UNIT = 65535


def bank_name(task: str, layout: str, seed0: int, n: int) -> str:
    return f"{task}_{layout}_s{seed0}_n{n}"


def _one(args):
    task, seed, layout = args
    scene = scene_from_seed(task, seed, Params(), layout)
    rm = build_routes(scene)
    return seed, scene.to_json(), rm


def build(
    task: str,
    n: int,
    out_root: str | Path,
    seed0: int = 0,
    layout: str = "eval",
    workers: int | None = None,
    verbose: bool = True,
) -> Path:
    """Build (or reuse) the bank of n solvable scenes. Returns its folder."""
    out = Path(out_root) / bank_name(task, layout, seed0, n)
    if (out / "fields.npy").exists() and (out / "index.npz").exists():
        return out
    workers = workers or max(1, (os.cpu_count() or 2) - 1)
    out.mkdir(parents=True, exist_ok=True)
    kept, seed = [], seed0
    with ProcessPoolExecutor(workers, mp_context=mp.get_context("forkserver")) as pool:
        while len(kept) < n:
            batch = [(task, s, layout) for s in range(seed, seed + max(workers * 4, 16))]
            seed += len(batch)
            if seed >= TEST_SEED_BASE:
                raise ValueError("training seeds would reach the spec's test seeds")
            for s, sj, rm in pool.map(_one, batch):
                if rm.solvable and len(kept) < n:
                    kept.append((s, sj, rm))
            if verbose:
                print(f"[bank {out.name}] {len(kept)}/{n} (seeds up to {seed})", flush=True)
    nx, ny = kept[0][2].fields.shape[1:]
    n_fields = np.array([rm.fields.shape[0] for _, _, rm in kept])
    field_off = np.concatenate(([0], np.cumsum(n_fields)[:-1]))
    fields = np.lib.format.open_memmap(
        out / "fields.tmp.npy", mode="w+", dtype=np.uint16, shape=(int(n_fields.sum()), nx, ny)
    )
    decisions = np.zeros((n, MAX_DECISIONS), dtype=np.int32)
    dec_cost = np.zeros((n, MAX_DECISIONS, 2))
    start_cost = np.zeros(n)
    margin = np.zeros(n)
    scenes = []
    for i, (_, sj, rm) in enumerate(kept):
        q = np.clip(np.rint(np.minimum(rm.fields, FIELD_CAP) / SCALE), 0, _MAX_UNIT)
        fields[field_off[i] : field_off[i] + n_fields[i]] = q.astype(np.uint16)
        for j, group in enumerate(rm.decisions):
            decisions[i, j] = sum(1 << k for k in group)
        dec_cost[i, : rm.n_decisions] = rm.dec_cost
        start_cost[i] = rm.start_cost
        margin[i] = rm.margin
        sj = dict(sj)
        sj["meta"] = dict(
            sj.get("meta") or {},
            bank_index=i,
            start_cost_m=round(rm.start_cost, 3),
            n_decisions=rm.n_decisions,
        )
        scenes.append(sj)
    fields.flush()
    del fields
    (out / "fields.tmp.npy").replace(out / "fields.npy")
    np.savez(
        out / "index.npz",
        field_off=field_off,
        n_fields=n_fields,
        decisions=decisions,
        dec_cost=dec_cost,
        start_cost=start_cost,
        margin=margin,
        cell=CELL,
        scale=SCALE,
        grid=(nx, ny),
    )
    (out / "scenes.json").write_text(json.dumps(scenes))
    if verbose:
        nd = np.bincount([rm.n_decisions for _, _, rm in kept], minlength=MAX_DECISIONS + 1)
        print(f"[bank {out.name}] done: decisions per scene {nd.tolist()}", flush=True)
    return out


class SceneBank:
    """A built bank, memory-mapped (cheap to open in every worker)."""

    def __init__(self, folder: str | Path):
        folder = Path(folder)
        self.folder = folder
        idx = np.load(folder / "index.npz")
        self.field_off, self.n_fields = idx["field_off"], idx["n_fields"]
        self.decisions, self.dec_cost = idx["decisions"], idx["dec_cost"]
        self.start_cost = idx["start_cost"]
        self.margin = idx["margin"]
        self.cell, self.scale = float(idx["cell"]), float(idx["scale"])
        self.fields = np.load(folder / "fields.npy", mmap_mode="r")
        self.scenes = [Scene.from_json(s) for s in json.loads((folder / "scenes.json").read_text())]

    def __len__(self) -> int:
        return len(self.scenes)

    def routes(self, i: int) -> RouteMap:
        nd = int((self.decisions[i] > 0).sum())
        off, k = int(self.field_off[i]), int(self.n_fields[i])
        groups = tuple(
            tuple(b for b in range(32) if int(m) >> b & 1) for m in self.decisions[i, :nd]
        )
        return RouteMap(
            self.scenes[i],
            self.fields[off : off + k],
            groups,
            self.dec_cost[i, :nd].copy(),
            float(self.start_cost[i]),
            self.cell,
            self.scale,
            float(self.margin[i]),
        )


class RouteCache:
    """Fields computed on demand for scenes outside any bank (evaluation scenes), kept in memory."""

    def __init__(self, params: Params | None = None, max_items: int = 4096):
        self.params = params or Params()
        self.max_items = max_items
        self._d: dict[str, RouteMap] = {}

    def get(self, scene: Scene) -> RouteMap:
        key = json.dumps(scene.to_json(), sort_keys=True)
        rm = self._d.get(key)
        if rm is None:
            if len(self._d) >= self.max_items:
                self._d.pop(next(iter(self._d)))
            rm = build_routes(scene, self.params)
            self._d[key] = rm
        return rm


def describe(folder: str | Path) -> dict:
    b = SceneBank(folder)
    nd = (b.decisions > 0).sum(1)
    return {
        "scenes": len(b),
        "decisions_per_scene": np.bincount(nd).tolist(),
        "start_cost_m": [
            round(float(np.min(b.start_cost)), 2),
            round(float(np.median(b.start_cost)), 2),
            round(float(np.max(b.start_cost)), 2),
        ],
        "fields": int(b.fields.shape[0]),
        "grid": list(b.fields.shape[1:]),
        "megabytes": round(b.fields.nbytes / 2**20, 1),
    }
