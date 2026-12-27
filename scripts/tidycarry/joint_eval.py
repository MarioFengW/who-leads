"""Pick joint PPO on the validation mix, then evaluate T1 and unseen T4/T8."""
import json
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch
from stable_baselines3 import PPO

from train_ppo import EVAL_KEY, SELECT_KEY, Params, evaluate, summarize


def score(job):
    path, kinds, count, key, shared = job
    torch.set_num_threads(1)
    model = PPO.load(path, device="cpu")
    stats = path.with_name(path.name.replace("model", "vecnormalize")).with_suffix(".pkl")
    with stats.open("rb") as file:
        norm = pickle.load(file)
    norm.training = False
    assert model.observation_space.shape == norm.obs_rms.mean.shape == (188,)
    assert model.action_space.shape == (6,)
    assert all(torch.isfinite(p).all() for p in model.policy.parameters())
    rows = {k: evaluate(model, norm, k, count, Params(), centralized=True, key=key,
                        shared_frame=shared)
            for k in kinds}
    return {"model": path.name, "key": key, "rows": rows,
            "summary": {k: summarize(v) for k, v in rows.items()}}


if __name__ == "__main__":
    root = Path(sys.argv[1])
    smoke = sys.argv[2] == "smoke"
    shared = json.loads((root / "cmd.txt").read_text().split("\n", 1)[1]).get("shared_frame", False)
    paths = sorted((root / "checkpoints").glob("model_*_steps.zip"),
                   key=lambda p: int(p.stem.split("_")[1])) + [root / "model.zip"]
    assert len(paths) > 1
    with ProcessPoolExecutor(max_workers=6) as pool:
        jobs = [(p, ("T1", "empty-short"), 1 if smoke else 16, SELECT_KEY, shared) for p in paths]
        scores = list(pool.map(score, jobs))
        (root / "selection.json").write_text(json.dumps(scores, indent=2))
        def rank(i):
            s = scores[i]["summary"]
            return 4 * s["T1"]["success"] + s["empty-short"]["success"], i
        best = paths[max(range(len(paths)), key=rank)]
        print("Selected", best, flush=True)
        jobs = [(best, (k,), 1 if smoke else 64, EVAL_KEY, shared) for k in ("T1", "T4", "T8")]
        for result in pool.map(score, jobs):
            kind = next(iter(result["summary"]))
            (root / f"test_{kind}.json").write_text(json.dumps(result, indent=2))
            print(result["summary"], flush=True)
    (root / "complete").write_text(best.name + "\n")
