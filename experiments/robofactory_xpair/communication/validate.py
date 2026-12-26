"""Make capacity-matched local and peer DP datasets with causal observations."""
from pathlib import Path
import sys
import json
import numpy as np
import h5py
import zarr


def prepare(name, count=150):
    base = Path("data/zarr_data")
    prefix = Path("data/h5_data") / ("Comm" + name)
    episodes = json.loads(prefix.with_suffix(".json").read_text())["episodes"]
    assert len(episodes) == count and all(ep["success"] for ep in episodes)
    seeds = [ep["episode_seed"] for ep in episodes]
    assert all(s < 1000 for s in seeds)
    print(name, count, "episodes,", len(set(seeds)), "distinct train/validation scenes")
    sources = [base / f"Comm{name}_Agent{i}_{count}.zarr" for i in range(2)]
    stores = [zarr.open(str(p), "r") for p in sources]
    ends = np.cumsum([ep["elapsed_steps"] for ep in episodes])
    states = []
    with h5py.File(prefix.with_suffix(".h5"), "r") as f:
        for i, store in enumerate(stores):
            np.testing.assert_array_equal(ends, store["meta/episode_ends"][:])
            assert store["data/head_camera"].shape == (ends[-1], 3, 240, 320)
            actions = store["data/action"][:]
            assert actions.shape == (ends[-1], 8) and np.isfinite(actions).all()
            # RGB[t] precedes action[t]. Match eval's last command and reset qpos.
            state = np.roll(actions, 1, axis=0)
            for start, end, ep in zip([0, *ends[:-1]], ends, episodes):
                traj = f["traj_" + str(ep["episode_id"])]
                np.testing.assert_allclose(actions[start:end], traj[f"actions/panda-{i}"][:], atol=1e-6)
                state[start, :7] = traj[f"obs/agent/panda-{i}/qpos"][0, :7]
                state[start, 7] = 1.
            states.append(state)
    for mode in ("Local", "Peer"):
        for i in range(2):
            dest = base / f"{mode}{name}_Agent{i}_{count}.zarr"
            out = zarr.open_group(str(dest), mode="a")
            extra = states[1-i] if mode == "Peer" else np.zeros_like(states[i])
            out.create_dataset("data/state", data=np.hstack((states[i], extra)), overwrite=True)
            for key in ("meta", "data/head_camera", "data/action"):
                target = (sources[i] / key).resolve()
                if (dest / key).resolve() != target:
                    (dest / key).symlink_to(target, target_is_directory=True)


if __name__ == "__main__":
    prepare(sys.argv[1])
