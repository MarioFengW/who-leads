"""Fit a guide independently of the frozen DP, using aligned per-arm Zarrs."""
import argparse
from pathlib import Path
import numpy as np
import torch
import zarr
from torch.nn import functional as F
from model import Guide, resize, H, D, HISTORY


def load(paths, limit=None):
    own, other = [zarr.open(str(p), mode="r") for p in paths]
    ends = own["meta/episode_ends"][:]
    if not np.array_equal(ends, other["meta/episode_ends"][:]):
        raise ValueError("Unaligned episode boundaries")
    for z in (own, other):
        if z["data/action"].shape != (ends[-1], D):
            raise ValueError("Invalid action shape")
    ends = ends[:limit]
    if len(ends) < 2 or np.any(np.diff(np.r_[0, ends]) < H + HISTORY):
        raise ValueError("Need at least two sufficiently long episodes")
    n = int(ends[-1])
    acts = torch.from_numpy(np.stack([z["data/action"][:n] for z in (own, other)], 1)).float()
    camera = own["data/head_camera"]
    if camera.shape[1] != 3 or camera.dtype != np.uint8 or len(camera) < n:
        raise ValueError("Expected aligned NCHW uint8 frames")
    frames = torch.empty(n, 3, 64, 80, dtype=torch.uint8)
    for i in range(0, n, 100):
        x = torch.from_numpy(camera[i:min(n, i+100)])
        frames[i:i+len(x)] = resize(x).round().byte()
    return ends, frames, acts


def windows(ends, episodes):
    starts = np.r_[0, ends[:-1]]
    return torch.cat([torch.arange(starts[e] + HISTORY, ends[e] - H + 1) for e in episodes])


def batch(data, t, device):
    _, frames, acts = data
    hist = t[:, None] + torch.arange(1-HISTORY, 1)
    # RGB[t] is pre-action. The last issued command is action[t-1].
    images = frames[hist].to(device).float() / 255
    state = acts[hist-1, 0].to(device)
    future = acts[t[:, None] + torch.arange(H)].to(device)
    return images, state, future


def run(g, data, indices, args, optimizer=None):
    g.train(optimizer is not None)
    rng = None if optimizer else torch.Generator().manual_seed(args.seed)
    order = indices[torch.randperm(len(indices), generator=rng)]
    stats = []
    for t in order.split(args.batch):
        if len(t) < 2:
            continue
        images, state, future = batch(data, t, args.device)
        ego, other = ((future - g.mean) / g.scale).unbind(2)
        pred = g.predict(images, state)
        scores = g.scores(ego, other)
        labels = torch.arange(len(t), device=args.device)
        rank = (F.cross_entropy(scores, labels) + F.cross_entropy(scores.T, labels)) / 2
        mse = F.mse_loss(pred, other)
        if optimizer:
            optimizer.zero_grad()
            (rank + mse).backward()
            optimizer.step()
        with torch.no_grad():
            def retrieval(partner):
                return (g.scores(ego, partner).argmax(0) == labels).float().mean()
            stats.append(torch.stack([rank.detach(), mse.detach(), retrieval(other),
                                      retrieval(pred), retrieval(pred.roll(1, 0))]))
    return torch.stack(stats).mean(0).tolist()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("arm0", type=Path)
    p.add_argument("arm1", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--ego", type=int, choices=[0, 1], required=True)
    p.add_argument("--limit", type=int)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--seed", type=int, default=100)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch", type=int, default=128)
    args = p.parse_args()
    if args.arm0.resolve() == args.arm1.resolve() or args.epochs < 1 or args.batch < 2:
        p.error("Use different paired stores, positive epochs and batch >= 2")
    if args.out.exists():
        p.error("Select a new output filename")
    torch.manual_seed(args.seed)
    paths = [args.arm0, args.arm1]
    data = load(paths[::-1] if args.ego else paths, args.limit)
    ends, _, acts = data
    split = max(1, len(ends) // 10)
    ids = np.random.default_rng(args.seed).permutation(len(ends))
    train = windows(ends, ids[split:])
    val = windows(ends, ids[:split])
    g = Guide().to(args.device)
    g.mean.copy_(acts[train].mean(0))
    g.scale.copy_(acts[train].std(0).clamp_min(0.02))
    opt = torch.optim.AdamW(g.parameters(), lr=3e-4)
    best = float("inf")
    print("epoch train/valid [contrastive_loss, forecast_mse, true_retrieval, predicted_retrieval, shuffled_retrieval]")
    for epoch in range(args.epochs):
        metrics = run(g, data, train, args, opt)
        with torch.no_grad():
            valid = run(g, data, val, args)
        print(epoch + 1, metrics, valid, flush=True)
        loss = sum(valid[:2])
        if not np.isfinite(loss):
            raise ValueError("Nonfinite validation loss")
        if loss < best:
            best = loss
            args.out.parent.mkdir(parents=True, exist_ok=True)
            torch.save(dict(state=g.state_dict(), ego=args.ego, epoch=epoch+1, valid=valid,
                            stores=[str(x) for x in paths], seed=args.seed,
                            validation_episodes=ids[:split].tolist()), args.out)


if __name__ == "__main__":
    main()
