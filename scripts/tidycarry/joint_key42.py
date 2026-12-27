"""Replay the previously selected joint PPO on the E2 key-42 layout."""
import json
import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import torch
from stable_baselines3 import PPO
import train_ppo as tp

ROOT = Path("runs/joint21-full")
KEY = 42
TASKS = ("T1", "T4", "T8")


def init(checkpoint):
    global model, norm, shared
    cfg = (checkpoint.parent if checkpoint.name == "model.zip" else checkpoint.parent.parent) / "cmd.txt"
    shared = json.loads(cfg.read_text().split("\n", 1)[1]).get("shared_frame", False)
    torch.set_num_threads(1)
    model = PPO.load(checkpoint, device="cpu")
    with checkpoint.with_name(checkpoint.name.replace("model", "vecnormalize")).with_suffix(".pkl").open("rb") as f:
        norm = pickle.load(f)
    norm.training = False


def trial(task, scene):
    env = tp.TidyCarryEnv(task, tp.Params(), record=False)
    obs, info = env.reset(scene=scene)
    while True:
        views = tp._obs(env, obs)
        joint = (tp.bar_frame(views) if shared else views).reshape(1, -1)
        actions, _ = model.predict(norm.normalize_obs(joint), deterministic=True)
        obs, _, term, trunc, info = env.step(actions.reshape(2, 3))
        if term or trunc:
            return dict(mode=task, seed=int(scene.seed), outcome=info["outcome"],
                        success=info["outcome"] == "success",
                        clean_success=info["outcome"] == "success" and bool(info["clean"]),
                        time=round(info["time"], 3), bump_decisions=info["bump_decisions"],
                        touch_count=info["touch_count"], contact_time=info["contact_time"])


if __name__ == "__main__":
    if len(sys.argv) > 1:
        ROOT = Path(sys.argv[1])
    start = time.monotonic()
    selected = (ROOT / "complete").read_text().strip()
    path = (ROOT if selected == "model.zip" else ROOT / "checkpoints") / selected
    out = ROOT / "key42"
    out.mkdir(exist_ok=True)
    scenes = {k: tp.eval_scenes(k, 32, tp.Params(), key=KEY) for k in TASKS}
    rows = {k: [] for k in TASKS}
    with ProcessPoolExecutor(12, initializer=init, initargs=(path,)) as pool:
        jobs = [pool.submit(trial, k, scenes[k][i]) for i in range(32) for k in TASKS]
        for n, f in enumerate(as_completed(jobs), 1):
            r = f.result()
            rows[r["mode"]].append(r)
            if n % 12 == 0:
                print(n, round(time.monotonic() - start, 1), "seconds", flush=True)
    for k, records in rows.items():
        records.sort(key=lambda r: r["seed"])
        assert [r["seed"] for r in records] == [s.seed for s in scenes[k]]
        summary = tp.summarize(records)
        print(k, summary)
        (out / f"{k}.json").write_text(json.dumps(dict(model=path.name, key=KEY,
            summary=summary, rows=records), indent=2))

    baseline = Path("runs/joint21-full")
    if ROOT != baseline and (baseline / "key42").is_dir():
        lines = ["Task,Original,SharedFrame,Trials,Gained,Lost"]
        for k in TASKS:
            ref = json.loads((baseline / "key42" / f"{k}.json").read_text())
            assert ref["key"] == KEY
            old = {r["seed"]: r["success"] for r in ref["rows"]}
            new = {r["seed"]: r["success"] for r in rows[k]}
            assert old.keys() == new.keys()
            gains = sum(new[i] and not old[i] for i in new)
            losses = sum(old[i] and not new[i] for i in new)
            lines.append(f"{k},{sum(old.values())},{sum(new.values())},{len(new)},{gains},{losses}")
        (out / "paired.csv").write_text("\n".join(lines) + "\n")
