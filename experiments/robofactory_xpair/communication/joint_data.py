"""Side-by-side RGB and two causal command histories predict one 16D joint action."""
from pathlib import Path
import sys

import numpy as np
import zarr


def build(task):
    base = Path("data/zarr_data")
    arms = [zarr.open(str(base / f"Peer{task}_Agent{i}_150.zarr"), "r") for i in range(2)]
    ends = arms[0]["meta/episode_ends"][:]
    np.testing.assert_array_equal(ends, arms[1]["meta/episode_ends"][:])
    state = arms[0]["data/state"][:]
    np.testing.assert_array_equal(state, np.roll(arms[1]["data/state"][:], 8, axis=1))
    actions = np.hstack([a["data/action"][:] for a in arms])
    out = zarr.open(str(base / f"Joint{task}_Agent0_150.zarr"), "w")
    out.create_dataset("data/state", data=state)
    out.create_dataset("data/action", data=actions)
    out.create_dataset("meta/episode_ends", data=ends)
    images = out.create_dataset("data/head_camera", shape=(int(ends[-1]), 3, 240, 640),
                                chunks=(100, 3, 240, 640), dtype="u1",
                                compressor=zarr.Blosc(cname="lz4", clevel=1, shuffle=0))
    for i in range(0, len(state), 100):
        images[i:i+100] = np.concatenate([a["data/head_camera"][i:i+100] for a in arms], axis=-1)
    print(task, "joint data", images.shape, actions.shape)


if __name__ == "__main__":
    build(sys.argv[1])
