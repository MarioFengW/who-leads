"""Replace just the command predictor in a trained adapter. Preserve the original split."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from demo_data import Demos, load_base, suffix, windows
from event_model import EventModel, HISTORY, load_net
from forecast import fit_timing, predict, metrics
from train import report, save


def partitions(ends, validation, seed):
    pool = [i for i in range(len(ends)) if i not in validation]
    if not validation or len(pool) < 2:
        raise ValueError("Need separate training, tuning and validation episodes")
    ids = np.random.default_rng(seed).permutation(pool)
    split = min(max(1, len(ends)//10), len(pool)-1)
    return ids[split:], ids[:split]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("old", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--checkpoint", help="Override path to the same frozen policy")
    p.add_argument("--stores", nargs=2, help="Override paths to the same original stores")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--seed", type=int, default=100)
    p.add_argument("--forecast-epochs", type=int, default=16)
    p.add_argument("--forecast-lr", type=float, default=.0005)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--max-false-alarm", type=float, default=.005)
    args = p.parse_args()
    if (min(args.forecast_epochs, args.forecast_lr, args.batch) <= 0
            or not 0 <= args.max_false_alarm <= 1):
        p.error("Invalid forecast settings")
    cfg = torch.load(args.old, map_location="cpu", weights_only=True)["config"]
    path = args.checkpoint or cfg["checkpoint"]
    base = load_base(path, args.device)
    before, payload = load_net(args.old, base, cfg["arm"], suffix(path))
    if payload["target"] != "command":
        p.error("Use an existing command adapter")
    args.out.mkdir(parents=True, exist_ok=False)
    paths = args.stores or [cfg["arm0"], cfg["arm1"]]
    data = Demos(base, paths, cfg["arm"], "command", cfg["limit"],
                 cfg["encode_batch"], forecast_only=True)
    if payload["ends"] != data.ends.tolist():
        raise ValueError("Episode boundaries changed")
    fit_ids, tune_ids = partitions(data.ends, payload["validation"], args.seed)
    train, tune, val = [windows(data.ends, ids) for ids in (fit_ids, tune_ids, payload["validation"])]
    torch.manual_seed(args.seed)
    after = EventModel(base.obs_feature_dim * HISTORY, cfg["proprio"], motion=True).to(args.device)
    after.adapter.load_state_dict(before.adapter.state_dict())
    after.prior.copy_(before.prior)
    del base
    best = fit_timing(after, data, train, tune, args, report)
    if not torch.equal(before.adapter.weight, after.adapter.weight):
        raise RuntimeError("Adapter changed during predictor training")
    results = {}
    for name, model in (("before", before), ("after", after)):
        logits = predict(model, data.rgb.to(args.device), data.state.to(args.device), val, args.batch)
        results[name] = metrics(logits, data.labels[val])
        report(stage=name, **results[name])
    payload.pop("state")
    # Denoising scores from the source checkpoint no longer apply.
    payload.pop("denoising", None)
    payload.update(motion=True, forecast=best, original_validation=results,
                   config=dict(cfg, checkpoint=path, arm0=paths[0], arm1=paths[1]),
                   refit=dict(vars(args), old=str(args.old), out=str(args.out),
                              tune_ids=tune_ids.tolist(), train_ids=fit_ids.tolist()))
    (args.out / "run.json").write_text(json.dumps(payload, indent=2, allow_nan=False))
    save(args.out / "best.pt", after, payload)


if __name__ == "__main__":
    main()
