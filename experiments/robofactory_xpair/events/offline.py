"""Paired DDPM draws on held-out *adapter* episodes. No simulator or future inputs at deployment."""
import argparse
import csv
from pathlib import Path

import numpy as np
import torch

from demo_data import Demos, load_base, suffix, windows
from event_model import EVENTS, FUTURE, LOCAL, generate, load_net


def pairs(data, ids):
    """Same grasp pose, partner still approaching versus beginning of joint closure."""
    starts = np.r_[0, data.ends[:-1]]
    a, b = data.own, data.partner
    for e in ids:
        lo, hi = starts[e], data.ends[e]
        close = np.flatnonzero(a[lo:hi, -1] < .99)
        if not len(close):
            continue
        t = lo + close[0]
        w = t - 12
        if w-lo < 3 or t+FUTURE > hi or np.max(abs(a[w-3:t]-a[t-1])) > .002:
            continue
        if np.linalg.norm(b[w, :7]-b[t-1, :7]) > .02:
            yield w, t


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint")
    p.add_argument("adapter")
    p.add_argument("csv", type=Path)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--count", type=int, default=64)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--pairs", action="store_true", help="Lift Barrier paired hold/close windows")
    p.add_argument("--stores", nargs=2, help="Override both stores for independent OOD data")
    p.add_argument("--k", type=int, default=3)
    p.add_argument("--modes", nargs="+", choices=LOCAL+("oracle", "force_none", "force_close"), default=[*LOCAL, "oracle"])
    args = p.parse_args()
    if min(args.count, args.batch) < 1 or args.csv.exists():
        p.error("Use positive counts and a fresh CSV")
    base = load_base(args.checkpoint, args.device)
    arm = torch.load(args.adapter, weights_only=True, map_location="cpu")["arm"]
    net, meta = load_net(args.adapter, base, arm, suffix(args.checkpoint))
    cfg = meta["config"]
    paths = args.stores or [cfg["arm0"], cfg["arm1"]]
    data = Demos(base, paths, arm, meta["target"], None if args.stores else cfg["limit"],
                 cfg["encode_batch"])
    if not args.stores and data.ends.tolist() != meta["ends"]:
        raise ValueError("Training data changed")
    ids = list(range(len(data.ends))) if args.stores else meta["validation"]
    rng = np.random.default_rng(args.seed)
    if args.pairs:
        points = list(pairs(data, ids))
        if not points:
            raise ValueError("No qualifying pairs. Try an independent jittered dataset.")
        rng.shuffle(points)
        indices = torch.tensor(points[:args.count]).flatten()
    else:
        w = windows(data.ends, ids)
        indices = w[rng.permutation(len(w))[:args.count]]
    rows = []
    for i, t in enumerate(indices.split(args.batch)):
        ctx, rgb, state, y, targets = data.batch(t, base.device)
        prob = net(rgb, state).softmax(1)
        for mode in args.modes:
            forced = {"force_none": 0, "force_close": 1}.get(mode)
            cond = y if forced is None else torch.full_like(y, forced)
            pred, trace = generate(base, net, ctx, prob, mode if forced is None else "oracle",
                                   args.seed+i, args.k, oracle=cond)
            error = (pred[:, -FUTURE:]-targets[:, -FUTURE:]).square().mean((1, 2))
            grip = base.normalizer["action"].unnormalize(pred)[:, -1, -1]
            for j, step in enumerate(t.tolist()):
                episode = int(np.searchsorted(data.ends, step, side="right"))
                last = float(data.own[step-1, -1])
                rows.append(dict(mode=mode, episode=episode, frame=step,
                                 truth=EVENTS[int(y[j])], forecast=EVENTS[int(prob[j].argmax())],
                                 p_close=float(prob[j, 1:3].sum()), mse=float(error[j]),
                                 actual_drop=last-float(data.own[step+FUTURE-1, -1]),
                                 proposed_drop=last-float(grip[j]),
                                 spread=float(trace["spread"][j]) if "spread" in trace else ""))
    with args.csv.open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    if {"force_none", "force_close"} <= set(args.modes):
        def drop(mode):
            return np.array([r["proposed_drop"] for r in rows if r["mode"] == mode])
        delta = drop("force_close") - drop("force_none")
        print("Forced close minus none, median gripper displacement", np.median(delta),
              "positive fraction", np.mean(delta > 0))
    for mode in args.modes:
        group = [r for r in rows if r["mode"] == mode]
        print(mode, len(group), "windows, normalized MSE", np.mean([r["mse"] for r in group]))
        if args.pairs:
            # The threshold is half the recorded closing displacement from the ready window.
            threshold = np.array([r["actual_drop"] for r in group[1::2]]) * .5
            if np.any(threshold <= 0):
                raise ValueError("Expected a closing ramp")
            early = np.array([r["proposed_drop"] for r in group[::2]]) < threshold
            ready = np.array([r["proposed_drop"] for r in group[1::2]]) >= threshold
            print("hold", early.sum(), "close", ready.sum(), "both", (early & ready).sum(), "/", len(early))


if __name__ == "__main__":
    main()
