"""Convert the two per-arm RGB streams in parallel with non-overlapping Zarr chunks."""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import h5py
import numpy as np
import zarr
from numcodecs import blosc

blosc.set_nthreads(1)
task = sys.argv[1]
base = Path("data/h5_data") / ("Comm"+task)
episodes = json.loads(base.with_suffix(".json").read_text())["episodes"]
assert len(episodes) == 150
ends = np.cumsum([e['elapsed_steps'] for e in episodes])
starts = np.r_[0, ends[:-1]]
n = int(ends[-1])
stores = [f"data/zarr_data/Comm{task}_Agent{i}_150.zarr" for i in range(2)]


def convert(job):
    i, lo = job
    hi = min(n, lo + 800)
    block = np.empty((hi-lo, 3, 240, 320), dtype='u1')
    with h5py.File(base.with_suffix('.h5'), 'r') as h:
        for j in np.flatnonzero((ends > lo) & (starts < hi)):
            a, b = max(lo, starts[j]), min(hi, ends[j])
            src = h[f"traj_{episodes[j]['episode_id']}/obs/sensor_data/head_camera_agent{i}/rgb"]
            assert len(src) >= ends[j]-starts[j]
            block[a-lo:b-lo] = src[a-starts[j]:b-starts[j]].transpose(0,3,1,2)
    zarr.open(stores[i], 'r+')['data/head_camera'][lo:hi] = block
    return hi-lo


if __name__ == '__main__':
    for i, path in enumerate(stores):
        out = zarr.open(path, "w")
        with h5py.File(base.with_suffix(".h5"), "r") as f:
            actions = np.vstack([f[f"traj_{e['episode_id']}/actions/panda-{i}"][:]
                                 for e in episodes]).astype("f")
        out.create_dataset("data/action", data=actions)
        out.create_dataset("meta/episode_ends", data=ends)
        out.create_dataset("data/head_camera", shape=(n,3,240,320), dtype="u1",
                           chunks=(100,3,240,320), compressor=zarr.Blosc(cname='lz4',clevel=1,shuffle=0))
    with ProcessPoolExecutor(10) as pool:
        total = 0
        for count in pool.map(convert, [(i,a) for a in range(0,n,800) for i in range(2)]):
            total += count
            print(total, "of", 2*n, flush=True)
        assert total == 2*n
